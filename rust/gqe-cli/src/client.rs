// Copyright 2026 NVIDIA Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::substrait_ext::ddl::{IntList, StorageOptionValue, storage_option_value};
use crate::substrait_ext::write::CopyFormat;

use arrow::array::{Array, BinaryArray, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::error::FlightError;
use arrow_flight::flight_descriptor::DescriptorType;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::sql::{
    CommandGetTables, CommandStatementSubstraitPlan, DoPutUpdateResult, ProstMessageExt,
    SubstraitPlan,
};
use arrow_flight::{Action, FlightData, FlightDescriptor};
use arrow_ipc::convert::try_schema_from_ipc_buffer;
use datafusion::catalog::TableProvider;
use datafusion::common::Statistics;
use datafusion::common::TableReference;
use datafusion::common::stats::Precision;
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::datasource::MemTable;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::prelude::{Expr, SessionConfig, SessionContext};
use datafusion::sql::planner::object_name_to_table_reference;
use datafusion::sql::sqlparser::ast::{
    CharacterLength, ColumnDef, ColumnOption, CopyLegacyOption, CopyOption, CopySource,
    CopyTarget, CreateTable, CreateTableOptions, DataType as SqlDataType, Expr as SqlExpr,
    FileFormat, HiveIOFormat, ObjectName, ObjectType, Set, SqlOption, Statement as SqlStatement,
    TableConstraint, Value, ValueWithSpan,
};
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion::sql::sqlparser::parser::Parser;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use futures::TryStreamExt;
use log::info;
use prost::Message;

/// Maximum decoding message size for incoming Flight RPC responses.
const MAX_DECODING_MESSAGE_SIZE: usize = 512 * 1024 * 1024;


/// Connect to a Flight SQL server and return a configured client.
pub(crate) async fn connect(
    server_url: &str,
) -> Result<FlightServiceClient<tonic::transport::Channel>, Box<dyn std::error::Error>> {
    let channel = tonic::transport::Endpoint::new(server_url.to_string())?
        .connect()
        .await?;
    Ok(FlightServiceClient::new(channel).max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE))
}

pub async fn run_against(
    server_url: &str,
    sql: &str,
    parquet_output: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let result = execute(server_url, sql).await?;
    present_result(&result, parquet_output).await
}

/// Execute a serialized `gqe.proto.PhysicalRelation` against a Flight SQL server
/// and print or persist the results.
pub async fn run_physical_plan_against(
    server_url: &str,
    plan_bytes: Vec<u8>,
    parquet_output: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut client = connect(server_url).await?;
    let batches = execute_physical_plan(&mut client, plan_bytes).await?;
    present_result(&ExecuteResult::Query(batches), parquet_output).await
}

async fn present_result(
    result: &ExecuteResult,
    parquet_output: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    match result {
        ExecuteResult::Query(batches) => {
            if let Some(path) = parquet_output {
                write_batches_to_parquet(batches, path).await?;
                let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                println!("Wrote {total_rows} row(s) to {path}");
            } else {
                let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                println!("Results ({total_rows} rows):");
                arrow::util::pretty::print_batches(batches)?;
            }
        }
        ExecuteResult::Statement(rows_affected) => {
            println!("Statement executed ({rows_affected} rows affected)");
        }
    }
    Ok(())
}

/// Result of executing SQL against a Flight SQL server.
pub enum ExecuteResult {
    /// Query result (SELECT, etc.) — zero or more record batches.
    Query(Vec<RecordBatch>),
    /// Statement result (CREATE, DROP, COPY, etc.) — number of rows affected,
    /// or -1 if the server did not report a count.
    Statement(i64),
}

/// Execute SQL via Flight SQL + Substrait and return the result.
pub async fn execute(
    server_url: &str,
    sql: &str,
) -> Result<ExecuteResult, Box<dyn std::error::Error>> {
    // 1. Connect to the server
    let mut client = connect(server_url).await?;

    // 2. Discover tables via GetTables (with schemas and row counts)
    let discovered_tables = discover_tables(&mut client).await?;

    info!(
        "Discovered {} table(s): {:?}",
        discovered_tables.len(),
        discovered_tables
            .iter()
            .map(|t| format!(
                "{}({})",
                t.name,
                t.row_count.map_or_else(|| "?".into(), |n| n.to_string())
            ))
            .collect::<Vec<_>>()
    );

    // 3. Build local SessionContext with discovered schemas (for SQL planning only)
    // Parse numeric literals like `0.05` as DECIMAL instead of FLOAT64 so SQL-mode
    // Flight plans match decimal semantics used by offline Substrait generation.
    //
    // Keep uncorrelated scalar subqueries rewritten to joins. By default DataFusion leaves them
    // in the plan as subquery expressions, which the GQE Substrait consumer does not parse.
    // DataFusion plans to remove this setting; parsing scalar subqueries in the consumer is
    // tracked in #512.
    let config = SessionConfig::new()
        .set_str("datafusion.sql_parser.parse_float_as_decimal", "true")
        .set_bool("datafusion.optimizer.enable_physical_uncorrelated_scalar_subquery", false);
    let ctx = SessionContext::new_with_config(config);
    for table_info in &discovered_tables {
        let provider = SchemaOnlyTable {
            schema: table_info.schema.clone(),
            row_count: table_info.row_count,
        };
        ctx.register_table(
            TableReference::bare(table_info.name.clone()),
            Arc::new(provider),
        )?;
    }

    // 4. Parse SQL into individual statements and execute
    // Some TPC-H queries (e.g. Q15) contain multiple statements (CREATE VIEW, SELECT, DROP VIEW)
    let statements = Parser::parse_sql(&PostgreSqlDialect {}, sql)?;
    let mut last_result = ExecuteResult::Query(vec![]);

    // Normalize DDL table names the way the query planner does, so CREATE/COPY
    // register the same catalog key a later SELECT resolves to:
    //   - unquoted idents are lowercased
    //   - quoted idents keep their case
    let normalize_idents = ctx
        .copied_config()
        .options()
        .sql_parser
        .enable_ident_normalization;

    for stmt in statements {
        match &stmt {
            // CREATE TABLE (not CTAS) — register locally, encode as Substrait DDL
            SqlStatement::CreateTable(create) if create.query.is_none() => {
                let sql_text = stmt.to_string();
                info!(
                    "Sending CREATE TABLE to server: {}",
                    &sql_text[..sql_text.len().min(80)]
                );

                let table_ref =
                    object_name_to_table_reference(create.name.clone(), normalize_idents)?;
                let table_name = table_ref.to_string();
                // ctx.sql is used only to derive the Arrow schema from the declared
                // columns and register the table locally for planning. Strip the WITH
                // clause and any EXTERNAL/STORED AS/LOCATION clauses so DataFusion sees a
                // plain CREATE TABLE. (These clauses may not even be supported by DataFusion's planner, which rejects CREATE TABLE WITH (...)
                // outright with NotImplemented, for example.)
                let sql_for_datafusion = {
                    let mut c = create.clone();
                    c.table_options = CreateTableOptions::None;
                    c.external = false;
                    c.file_format = None;
                    c.location = None;
                    c.hive_formats = None;
                    SqlStatement::CreateTable(c).to_string()
                };
                ctx.sql(&sql_for_datafusion).await?;
                let planned_schema: SchemaRef =
                    Arc::new(ctx.table(table_ref.clone()).await?.schema().as_arrow().clone());
                // DataFusion plans CHAR(1) as a plain Utf8 column, which is also how the server
                // reports the column and what a later COPY sends. Only the DDL that creates the
                // table has to say that the column is stored as one byte, so mark the columns
                // declared CHAR(1) in the schema that is encoded for the server.
                let schema = mark_single_char_columns(&planned_schema, &create.columns);

                let unique_keys = collect_unique_keys(&create.columns, &create.constraints);

                let storage_options = storage_options_for_create_table(create)?;

                let plan_bytes = if create.or_replace {
                    crate::substrait_ext::ddl::encode_create_or_replace_table(
                        &table_name,
                        schema.as_ref(),
                        &unique_keys,
                        &storage_options,
                    )
                } else {
                    crate::substrait_ext::ddl::encode_create_table(
                        &table_name,
                        schema.as_ref(),
                        &unique_keys,
                        &storage_options,
                    )
                };
                let rows = execute_substrait_update(&mut client, plan_bytes).await?;
                last_result = ExecuteResult::Statement(rows);
            }

            // DROP TABLE — encode as Substrait DDL
            SqlStatement::Drop {
                object_type: ObjectType::Table,
                if_exists,
                names,
                ..
            } => {
                let table_ref =
                    object_name_to_table_reference(names[0].clone(), normalize_idents)?;
                let table_name = table_ref.to_string();
                info!("Sending DROP TABLE to server: {table_name}");

                let plan_bytes = if *if_exists {
                    crate::substrait_ext::ddl::encode_drop_table_if_exists(&table_name)
                } else {
                    crate::substrait_ext::ddl::encode_drop_table(&table_name)
                };
                let rows = execute_substrait_update(&mut client, plan_bytes).await?;
                last_result = ExecuteResult::Statement(rows);
                let _ = ctx.deregister_table(table_ref);
            }

            // COPY <table> FROM | TO '<path>' — encode as Substrait Write
            SqlStatement::Copy {
                source,
                to,
                target,
                options,
                legacy_options,
                values,
            } => {
                let copy = parse_copy(source, *to, target, options, legacy_options, values)?;
                let table_ref =
                    object_name_to_table_reference(copy.table_name.clone(), normalize_idents)?;
                let table_name = table_ref.to_string();
                let path = copy.path.to_string();
                let format = copy.format;
                let direction = if copy.to { "TO" } else { "FROM" };
                info!(
                    "Sending COPY to server: {table_name} {direction} '{path}' (FORMAT {format:?})"
                );

                let schema: SchemaRef =
                    Arc::new(ctx.table(table_ref.clone()).await?.schema().as_arrow().clone());

                if copy.to {
                    // An export does not change the table, so its local schema stays registered.
                    let plan_bytes = crate::substrait_ext::write::encode_copy_to_snapshot(
                        &table_name,
                        &path,
                        schema.as_ref(),
                    );
                    let rows_affected = execute_substrait_update(&mut client, plan_bytes).await?;
                    last_result = ExecuteResult::Statement(rows_affected);
                    info!("COPY exported {table_name} to '{path}'");
                    continue;
                }

                let plan_bytes = crate::substrait_ext::write::encode_copy_from(
                    &table_name,
                    &path,
                    format,
                    schema.as_ref(),
                );
                let rows_affected = execute_substrait_update(&mut client, plan_bytes).await?;
                last_result = ExecuteResult::Statement(rows_affected);
                info!("COPY loaded {rows_affected} row(s) into {table_name}");

                ctx.deregister_table(table_ref.clone())?;
                let provider = SchemaOnlyTable {
                    schema,
                    row_count: None,
                };
                ctx.register_table(table_ref, Arc::new(provider))?;
            }

            // SHOW <name> | SHOW ALL
            SqlStatement::ShowVariable { variable } => {
                let name = variable.iter().map(|i| i.value.as_str()).collect::<Vec<_>>().join(".");
                let batches = execute_get_session_options(&mut client, &name).await?;
                last_result = ExecuteResult::Query(batches);
            }

            // SET optimization_parameter TO value
            SqlStatement::Set(Set::SingleAssignment { variable, values, .. }) => {
                let name = variable.to_string();
                let val = values.first().ok_or("SET statement has no value")?;
                let option_value = infer_session_option_value(val);
                info!("Sending SET {name} to server");
                execute_set_session_options(&mut client, &name, option_value).await?;
                last_result = ExecuteResult::Statement(0);
            }

            // All other SQL — plan via DataFusion and send as Substrait
            _ => {
                let sql_text = stmt.to_string();
                info!("Planning SQL: {}", &sql_text[..sql_text.len().min(80)]);
                let df = ctx.sql(&sql_text).await?;
                let plan = df.into_optimized_plan()?;

                let substrait_plan = to_substrait_plan(&plan, &ctx.state())?;

                let mut plan_bytes = Vec::new();
                substrait_plan.encode(&mut plan_bytes)?;
                info!("Substrait plan size: {} bytes", plan_bytes.len());

                let batches = execute_substrait_plan(&mut client, plan_bytes).await?;
                last_result = ExecuteResult::Query(batches);
            }
        }
    }

    Ok(last_result)
}

/// A `COPY <table> FROM | TO '<path>'` statement whose every part gqe-cli honours.
struct CopyStatement<'a> {
    table_name: &'a ObjectName,
    path: &'a str,
    format: CopyFormat,
    /// `COPY ... TO`, which exports the table, rather than `COPY ... FROM`.
    to: bool,
}

/// Accept only `COPY <table> FROM '<path>' [(FORMAT parquet | snapshot)]` and
/// `COPY <table> TO '<path>' (FORMAT snapshot)`.
///
/// Every other form and option is rejected rather than ignored, so a COPY never loads or exports
/// something other than what the statement says. Every field of the statement is taken explicitly,
/// so a field added by a newer sqlparser must be handled here before this compiles.
fn parse_copy<'a>(
    source: &'a CopySource,
    to: bool,
    target: &'a CopyTarget,
    options: &[CopyOption],
    legacy_options: &[CopyLegacyOption],
    values: &[Option<String>],
) -> Result<CopyStatement<'a>, String> {
    let CopySource::Table {
        table_name,
        columns,
    } = source
    else {
        return Err("COPY requires a table; COPY of a query is not supported".into());
    };
    if !columns.is_empty() {
        return Err(
            "COPY with a column list is not supported; COPY copies every column of the table"
                .into(),
        );
    }
    let CopyTarget::File { filename } = target else {
        return Err(format!(
            "COPY {} {target} is not supported; give a file or directory path",
            if to { "TO" } else { "FROM" }
        ));
    };
    if !legacy_options.is_empty() || !values.is_empty() {
        return Err("COPY legacy options and inline data are not supported".into());
    }
    let mut format = None;
    for option in options {
        match option {
            CopyOption::Format(ident) if format.is_none() => {
                format = Some(ident.value.parse::<CopyFormat>()?);
            }
            CopyOption::Format(_) => return Err("COPY FORMAT is given more than once".into()),
            other => return Err(format!("COPY option {other} is not supported")),
        }
    }
    if to && format != Some(CopyFormat::Snapshot) {
        return Err("COPY TO supports only (FORMAT snapshot)".into());
    }
    Ok(CopyStatement {
        table_name,
        path: filename,
        format: format.unwrap_or(CopyFormat::Parquet),
        to,
    })
}

/// Metadata about a discovered table.
pub struct DiscoveredTable {
    pub name: String,
    pub schema: SchemaRef,
    pub row_count: Option<usize>,
}

/// Connect to a server, perform handshake, and discover tables with schemas and row counts.
pub async fn discover(
    server_url: &str,
) -> Result<Vec<DiscoveredTable>, Box<dyn std::error::Error>> {
    let mut client = connect(server_url).await?;
    discover_tables(&mut client).await
}

/// Whether a declared SQL column type is `CHAR(1)`.
///
/// Other lengths (and `CHAR` without a length) stay plain strings. DataFusion rejects the
/// `CHARACTER(n)` spelling as an unsupported type, so `CREATE TABLE` never gets that far.
fn is_single_char_sql_type(data_type: &SqlDataType) -> bool {
    match data_type {
        SqlDataType::Char(Some(length)) => {
            matches!(length, CharacterLength::IntegerLength { length: 1, .. })
        }
        _ => false,
    }
}

/// Mark the string fields of `schema` whose declared SQL type is `CHAR(1)`.
///
/// `schema` is the planned schema of the `CREATE TABLE` statement that declares `columns`; the
/// fields are in the same order as the declared columns.
fn mark_single_char_columns(schema: &SchemaRef, columns: &[ColumnDef]) -> SchemaRef {
    if schema.fields().len() != columns.len() {
        return schema.clone();
    }
    let fields: Vec<Arc<Field>> = schema
        .fields()
        .iter()
        .zip(columns)
        .map(|(field, column)| {
            if is_single_char_sql_type(&column.data_type)
                && crate::substrait_ext::types::is_string_type(field.data_type())
            {
                Arc::new(crate::substrait_ext::types::mark_single_char(field.as_ref().clone()))
            } else {
                field.clone()
            }
        })
        .collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

/// A schema-only TableProvider that holds no data but reports statistics.
/// Used on the client side so the optimizer has row counts for cost-based decisions.
#[derive(Debug)]
struct SchemaOnlyTable {
    schema: SchemaRef,
    row_count: Option<usize>,
}

#[async_trait::async_trait]
impl TableProvider for SchemaOnlyTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        datafusion::logical_expr::TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn datafusion::catalog::Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let projected_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices)?),
            None => self.schema.clone(),
        };
        Ok(Arc::new(EmptyExec::new(projected_schema)))
    }

    /// Report every filter as `Inexact` so predicates reach `TableScan.filters`
    /// and are encoded into the Substrait `ReadRel.filter`.
    ///
    /// `Inexact` copies the predicate rather than moving it, retaining the
    /// `Filter` node above the scan. The engine lowers `ReadRel.filter` into the
    /// read task's partial filter and uses it as a pruning hint, not as exact
    /// filtering.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> datafusion::common::Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
        Ok(vec![
            datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
            filters.len()
        ])
    }

    fn statistics(&self) -> Option<Statistics> {
        self.row_count.map(|n| Statistics {
            num_rows: Precision::Exact(n),
            total_byte_size: Precision::Absent,
            column_statistics: vec![],
        })
    }
}

impl fmt::Display for SchemaOnlyTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SchemaOnlyTable")
    }
}

async fn discover_tables(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
) -> Result<Vec<DiscoveredTable>, Box<dyn std::error::Error>> {
    let get_tables = CommandGetTables {
        catalog: None,
        db_schema_filter_pattern: None,
        table_name_filter_pattern: None,
        table_types: vec![],
        include_schema: true,
    };

    let descriptor = FlightDescriptor {
        r#type: DescriptorType::Cmd as i32,
        cmd: get_tables.as_any().encode_to_vec().into(),
        path: vec![],
    };

    let request = tonic::Request::new(descriptor);

    let flight_info = client.get_flight_info(request).await?.into_inner();
    let ticket = flight_info.endpoint[0].ticket.clone().unwrap();

    let do_get_request = tonic::Request::new(ticket);

    let stream = client.do_get(do_get_request).await?.into_inner();
    let batches = decode_flight_data_stream(stream).await?;

    let mut discovered_tables = vec![];
    for batch in &batches {
        let table_names = batch
            .column_by_name("table_name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let table_schemas = batch
            .column_by_name("table_schema")
            .unwrap()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        let row_counts = batch
            .column_by_name("row_count")
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>());

        for i in 0..batch.num_rows() {
            let name = table_names.value(i).to_string();
            let schema_bytes = table_schemas.value(i);
            let schema = try_schema_from_ipc_buffer(schema_bytes)?;
            let row_count = row_counts
                .filter(|arr| !arr.is_null(i))
                .map(|arr| arr.value(i) as usize);
            discovered_tables.push(DiscoveredTable {
                name,
                schema: Arc::new(schema),
                row_count,
            });
        }
    }
    Ok(discovered_tables)
}

async fn execute_physical_plan(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    plan_bytes: Vec<u8>,
) -> Result<Vec<RecordBatch>, Box<dyn std::error::Error>> {
    // Bytes are already serialized; use prost::Name only for the type URL.
    let any = prost_types::Any {
        type_url: <crate::gqe::proto::PhysicalRelation as prost::Name>::type_url(),
        value: plan_bytes.into(),
    };

    let descriptor = FlightDescriptor {
        r#type: DescriptorType::Cmd as i32,
        cmd: any.encode_to_vec().into(),
        path: vec![],
    };

    let request = tonic::Request::new(descriptor);

    let flight_info = client.get_flight_info(request).await?.into_inner();

    let ticket = flight_info.endpoint[0].ticket.clone().unwrap();
    let do_get_request = tonic::Request::new(ticket);

    let stream = client.do_get(do_get_request).await?.into_inner();
    decode_flight_data_stream(stream).await
}

async fn execute_substrait_plan(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    plan_bytes: Vec<u8>,
) -> Result<Vec<RecordBatch>, Box<dyn std::error::Error>> {
    let substrait_msg = SubstraitPlan {
        plan: plan_bytes.into(),
        version: "0.63.0".to_string(),
    };
    let cmd = CommandStatementSubstraitPlan {
        plan: Some(substrait_msg),
        transaction_id: None,
    };

    let descriptor = FlightDescriptor {
        r#type: DescriptorType::Cmd as i32,
        cmd: cmd.as_any().encode_to_vec().into(),
        path: vec![],
    };

    let request = tonic::Request::new(descriptor);

    let flight_info = client.get_flight_info(request).await?.into_inner();

    let ticket = flight_info.endpoint[0].ticket.clone().unwrap();
    let do_get_request = tonic::Request::new(ticket);

    let stream = client.do_get(do_get_request).await?.into_inner();
    decode_flight_data_stream(stream).await
}

/// Execute a Substrait plan via DoPut (for statements that don't return rows).
/// Returns the number of rows affected.
async fn execute_substrait_update(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    plan_bytes: Vec<u8>,
) -> Result<i64, Box<dyn std::error::Error>> {
    let substrait_msg = SubstraitPlan {
        plan: plan_bytes.into(),
        version: "0.63.0".to_string(),
    };
    let cmd = CommandStatementSubstraitPlan {
        plan: Some(substrait_msg),
        transaction_id: None,
    };

    let descriptor = FlightDescriptor {
        r#type: DescriptorType::Cmd as i32,
        cmd: cmd.as_any().encode_to_vec().into(),
        path: vec![],
    };

    // DoPut expects a stream of FlightData.  The first message carries the
    // descriptor (the command); no record batches follow for a pure statement.
    let flight_data = FlightData {
        flight_descriptor: Some(descriptor),
        ..Default::default()
    };

    let request = tonic::Request::new(futures::stream::iter(vec![flight_data]));

    let mut response_stream = client.do_put(request).await?.into_inner();

    // The server returns a single PutResult containing a serialized
    // DoPutUpdateResult with the record_count field.
    if let Some(put_result) = response_stream.message().await? {
        let update_result = DoPutUpdateResult::decode(put_result.app_metadata)?;
        Ok(update_result.record_count)
    } else {
        Ok(0)
    }
}

/// Format a `SessionOptionValue` as a human-readable string for display.
fn format_session_option_value(v: &crate::flight_ext::session::SessionOptionValue) -> String {
    use crate::flight_ext::session::session_option_value::ValueType;
    match &v.value_type {
        Some(ValueType::BoolValue(b)) => b.to_string(),
        Some(ValueType::Int64Value(i)) => i.to_string(),
        Some(ValueType::DoubleValue(f)) => f.to_string(),
        Some(ValueType::StringValue(s)) => s.clone(),
        Some(ValueType::StringListValue(l)) => l.values.join(", "),
        None => "<unset>".to_string(),
    }
}

/// Send `GetSessionOptions` and return as a RecordBatch.
///
/// `name` is either `"ALL"` (case-insensitive) to return all options, or an exact key name.
async fn execute_get_session_options(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    name: &str,
) -> Result<Vec<RecordBatch>, Box<dyn std::error::Error>> {
    use crate::flight_ext::session::{GetSessionOptionsRequest, GetSessionOptionsResult};
    use prost::Message;

    let body = GetSessionOptionsRequest {}.encode_to_vec();
    let action = Action { r#type: "GetSessionOptions".to_string(), body: body.into() };

    let mut stream = client.do_action(tonic::Request::new(action)).await?.into_inner();

    let mut all_options = std::collections::HashMap::new();
    while let Some(result) = stream.message().await? {
        let response = GetSessionOptionsResult::decode(result.body.as_ref())?;
        all_options.extend(response.session_options);
    }

    let mut names: Vec<String> = if name.eq_ignore_ascii_case("ALL") {
        all_options.keys().cloned().collect()
    } else {
        all_options.keys().filter(|k| k.as_str() == name).cloned().collect()
    };
    names.sort();

    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("value", DataType::Utf8, false),
    ]));

    if names.is_empty() {
        return Ok(vec![RecordBatch::new_empty(schema)]);
    }

    let name_col: arrow::array::StringArray =
        names.iter().map(|n| Some(n.as_str())).collect();
    let value_col: arrow::array::StringArray = names
        .iter()
        .map(|n| Some(format_session_option_value(all_options.get(n).unwrap())))
        .collect();

    Ok(vec![RecordBatch::try_new(schema, vec![Arc::new(name_col), Arc::new(value_col)])?])
}

/// Extract the WITH (...) clause of a CREATE TABLE statement as a typed option map.
///
/// Keys are lowercased. Values are encoded as `StorageOptionValue`:
/// single-quoted strings and identifiers become `StringVal`; integer literals
/// become `IntVal`; ARRAY[...] and tuple expressions of integers become
/// `IntListVal`; anything else falls back to `StringVal`.
fn extract_with_options(
    options: &CreateTableOptions,
) -> Result<HashMap<String, StorageOptionValue>, Box<dyn std::error::Error>> {
    let opts = match options {
        CreateTableOptions::With(opts) => opts.as_slice(),
        CreateTableOptions::None => return Ok(HashMap::new()),
        other => return Err(format!("Unsupported CREATE TABLE options syntax: {other}").into()),
    };
    let mut map = HashMap::with_capacity(opts.len());
    for opt in opts {
        match opt {
            SqlOption::KeyValue { key, value } => {
                let k = key.value.to_lowercase();
                let v = sql_expr_to_storage_option_value(value)?;
                if map.insert(k.clone(), v).is_some() {
                    return Err(format!("Duplicate WITH option: {k}").into());
                }
            }
            other => return Err(format!("Unsupported WITH option syntax: {other}").into()),
        }
    }
    // Parquet-backed tables are created via CREATE EXTERNAL TABLE, not the WITH clause.
    // The server still accepts a `parquet_file` storage option (that's how the external
    // table path encodes it), so it must be rejected here rather than left to fail
    // server-side, where it would silently succeed as a second way to make the same table.
    if let Some(StorageOptionValue {
        value: Some(storage_option_value::Value::StringVal(s)),
    }) = map.get("storage_kind")
    {
        if s.eq_ignore_ascii_case("parquet_file") {
            return Err("WITH (storage_kind = 'parquet_file') is not supported; \
                use CREATE EXTERNAL TABLE ... STORED AS PARQUET LOCATION '...'"
                .into());
        }
    }
    Ok(map)
}

/// Collects the unique key constraints of a CREATE TABLE (single-column and composite) as lists
/// of column indexes. A table-level key is skipped if any of its columns can't be resolved.
fn collect_unique_keys(columns: &[ColumnDef], constraints: &[TableConstraint]) -> Vec<Vec<u32>> {
    let column_names: Vec<String> = columns.iter().map(|c| c.name.value.to_lowercase()).collect();
    let mut unique_keys: Vec<Vec<u32>> = Vec::new();

    // Inline: col TYPE ... UNIQUE / PRIMARY KEY (always single-column)
    for (idx, col_def) in columns.iter().enumerate() {
        for opt in &col_def.options {
            if matches!(opt.option, ColumnOption::Unique(_) | ColumnOption::PrimaryKey(_)) {
                unique_keys.push(vec![idx as u32]);
            }
        }
    }

    // Table-level: PRIMARY KEY (cols...) / UNIQUE (cols...)
    for constraint in constraints {
        let cols = match constraint {
            TableConstraint::PrimaryKey(c) => Some(c.columns.as_slice()),
            TableConstraint::Unique(c) => Some(c.columns.as_slice()),
            _ => None,
        };
        let Some(cols) = cols else { continue };

        // Resolve every column to its index; skip the whole key if any can't be resolved.
        let mut indices: Vec<u32> = Vec::with_capacity(cols.len());
        let mut all_resolved = true;
        for col in cols {
            if let SqlExpr::Identifier(ident) = &col.column.expr {
                let name = ident.value.to_lowercase();
                if let Some(idx) = column_names.iter().position(|n| n == &name) {
                    indices.push(idx as u32);
                    continue;
                }
            }
            all_resolved = false;
            break;
        }
        if all_resolved && !indices.is_empty() {
            unique_keys.push(indices);
        }
    }

    unique_keys
}

/// Derive the storage option map for a CREATE TABLE statement.
///
/// A statement is treated as parquet-backed when it carries any file-backed clause
/// (STORED AS / LOCATION / ROW FORMAT), with or without the EXTERNAL keyword — EXTERNAL
/// is optional, matching the leniency of Hive/Spark. Routing every file-backed clause to
/// the parquet builder (rather than letting it fall through) is what prevents a stray
/// STORED AS / LOCATION from silently producing an empty in-memory table.
///
/// - `[EXTERNAL] TABLE ... STORED AS PARQUET LOCATION '...'` -> parquet_file option.
/// - `CREATE TABLE ... WITH (...)`                           -> in-memory storage options.
fn storage_options_for_create_table(
    create: &CreateTable,
) -> Result<HashMap<String, StorageOptionValue>, Box<dyn std::error::Error>> {
    // NB: sqlparser sets hive_formats to Some(empty) even for a plain CREATE TABLE, so test
    // its *content* (an actual STORED AS / LOCATION) rather than is_some() -- otherwise every
    // table would route to the parquet builder.
    let hive_file_backed = create
        .hive_formats
        .as_ref()
        .is_some_and(|hive| hive.storage.is_some() || hive.location.is_some());
    let is_file_backed = create.external
        || create.file_format.is_some()
        || create.location.is_some()
        || hive_file_backed;
    if is_file_backed {
        build_file_backed_storage_options(create)
    } else {
        extract_with_options(&create.table_options)
    }
}

/// Build the `parquet_file` storage option map for a `[EXTERNAL] TABLE ... STORED AS PARQUET
/// LOCATION '...'` statement. The result is the same option the server consumes, so no
/// server-side change is needed.
fn build_file_backed_storage_options(
    create: &CreateTable,
) -> Result<HashMap<String, StorageOptionValue>, Box<dyn std::error::Error>> {
    // STORED AS / LOCATION always populate hive_formats (the flat file_format/location
    // fields are only *additionally* set for CREATE EXTERNAL TABLE), so read both from
    // hive_formats uniformly, independent of the EXTERNAL keyword.
    let (format, location) = match &create.hive_formats {
        Some(hive) => {
            let format = match &hive.storage {
                Some(HiveIOFormat::FileFormat { format }) => Some(*format),
                _ => None,
            };
            (format, hive.location.clone())
        }
        None => (None, None),
    };

    match format {
        Some(FileFormat::PARQUET) => {}
        Some(other) => {
            return Err(format!("only STORED AS PARQUET is supported, got {other:?}").into());
        }
        None => return Err("a file-backed table requires STORED AS PARQUET".into()),
    }
    let location = location.ok_or("a file-backed table requires a LOCATION")?;
    // STORED AS / LOCATION and WITH (...) are two ways to specify storage; reject the
    // contradiction.
    if !matches!(create.table_options, CreateTableOptions::None) {
        return Err("a file-backed table does not accept a WITH clause".into());
    }
    let string_val = |v: &str| StorageOptionValue {
        value: Some(storage_option_value::Value::StringVal(v.to_string())),
    };
    Ok(HashMap::from([
        ("storage_kind".to_string(), string_val("parquet_file")),
        ("location".to_string(), string_val(&location)),
    ]))
}

/// If every element of `iter` is an integer literal, return an `IntListVal`
/// carrying those integers; otherwise return a `StringVal` of `expr`'s SQL text.
fn int_list_or_string<'a, I>(iter: I, expr: &SqlExpr) -> storage_option_value::Value
where
    I: IntoIterator<Item = &'a SqlExpr>,
{
    let maybe_ints: Option<Vec<i64>> = iter
        .into_iter()
        .map(|e| match e {
            SqlExpr::Value(ValueWithSpan { value: Value::Number(n, _), .. }) => {
                n.parse::<i64>().ok()
            }
            _ => None,
        })
        .collect();
    match maybe_ints {
        Some(values) => storage_option_value::Value::IntListVal(IntList { values }),
        None => storage_option_value::Value::StringVal(expr.to_string()),
    }
}

/// Convert a SQL expression from a WITH clause into a typed `StorageOptionValue`.
///
/// Single-quoted strings become `StringVal` (quotes stripped).
/// Integer literals become `IntVal`. Non-integer numbers fall back to `StringVal`.
/// ARRAY[n, ...] expressions of integers become `IntListVal`;
/// mixed-type arrays fall back to `StringVal` of the SQL text.
/// Unquoted identifiers are rejected: WITH option values must be explicit
/// quoted strings, numbers, or arrays.
fn sql_expr_to_storage_option_value(
    expr: &SqlExpr,
) -> Result<StorageOptionValue, Box<dyn std::error::Error>> {
    use storage_option_value::Value as Opt;
    let v = match expr {
        SqlExpr::Value(ValueWithSpan { value: Value::SingleQuotedString(s), .. }) => {
            Opt::StringVal(s.clone())
        }
        SqlExpr::Value(ValueWithSpan { value: Value::Number(n, _), .. }) => {
            if let Ok(i) = n.parse::<i64>() { Opt::IntVal(i) } else { Opt::StringVal(n.clone()) }
        }
        SqlExpr::Identifier(ident) => {
            return Err(format!(
                "WITH option value must be a quoted string, integer, or array; \
                 got bare identifier '{}'. Did you mean '{}'?",
                ident.value, ident.value
            )
            .into());
        }
        SqlExpr::Array(arr) => int_list_or_string(&arr.elem, expr),
        other => Opt::StringVal(other.to_string()),
    };
    Ok(StorageOptionValue { value: Some(v) })
}

/// Map a sqlparser expression to a typed `SessionOptionValue` variant.
///
/// Numeric literals are interpreted as `i64` when integral, `f64` otherwise.
/// NULL clears an optional setting; unrecognised expressions fall back to strings.
fn infer_session_option_value(
    expr: &SqlExpr,
) -> Option<crate::flight_ext::session::session_option_value::ValueType> {
    use crate::flight_ext::session::session_option_value::ValueType;
    Some(match expr {
        SqlExpr::Value(ValueWithSpan { value: Value::Null, .. }) => return None,
        SqlExpr::Value(ValueWithSpan { value: Value::Boolean(b), .. }) => ValueType::BoolValue(*b),
        SqlExpr::Value(ValueWithSpan { value: Value::Number(s, _), .. }) => {
            if let Ok(i) = s.parse::<i64>() {
                ValueType::Int64Value(i)
            } else if let Ok(f) = s.parse::<f64>() {
                ValueType::DoubleValue(f)
            } else {
                ValueType::StringValue(s.clone())
            }
        }
        SqlExpr::Value(ValueWithSpan { value: Value::SingleQuotedString(s), .. }) => {
            ValueType::StringValue(s.clone())
        }
        other => ValueType::StringValue(other.to_string()),
    })
}

/// Send a `SetSessionOptions` DoAction to the server for a single (name, value) pair.
async fn execute_set_session_options(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    name: &str,
    value: Option<crate::flight_ext::session::session_option_value::ValueType>,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::flight_ext::session::{
        SessionOptionValue, SetSessionOptionsRequest, SetSessionOptionsResult,
    };
    use prost::Message;

    let sent = SessionOptionValue { value_type: value };
    let mut session_options = std::collections::HashMap::new();
    session_options.insert(name.to_string(), sent.clone());
    let body = SetSessionOptionsRequest { session_options }.encode_to_vec();

    let action = Action {
        r#type: "SetSessionOptions".to_string(),
        body: body.into(),
    };

    let mut stream = client.do_action(tonic::Request::new(action)).await?.into_inner();
    let mut errors = std::collections::HashMap::new();
    while let Some(result) = stream.message().await? {
        errors.extend(SetSessionOptionsResult::decode(result.body.as_ref())?.errors);
    }

    // The server applies valid options and reports the others without failing the RPC, so a
    // rejected SET would otherwise go unnoticed and leave the option at its previous value.
    // Fail instead, so that callers never run with a setting they did not ask for.
    let rejections = rejected_session_options(&errors, &sent);
    if rejections.is_empty() {
        Ok(())
    } else {
        Err(rejections.join("\n").into())
    }
}

/// Describe each option the server rejected in a `SetSessionOptionsResult`, one line each.
///
/// `sent` is the value that was sent (one option per request). Sorted by option name.
fn rejected_session_options(
    errors: &std::collections::HashMap<
        String,
        crate::flight_ext::session::set_session_options_result::Error,
    >,
    sent: &crate::flight_ext::session::SessionOptionValue,
) -> Vec<String> {
    use crate::flight_ext::session::session_option_value::ValueType;
    use crate::flight_ext::session::set_session_options_result as res;

    let mut names: Vec<&String> = errors.keys().collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let reason = match errors[name].value {
                res::ERROR_VALUE_INVALID_NAME => "unknown option name",
                res::ERROR_VALUE_INVALID_VALUE => "invalid value",
                res::ERROR_VALUE_ERROR => "error",
                res::ERROR_VALUE_UNSPECIFIED => "unspecified error",
                _ => "unknown error",
            };
            let sent_type = match &sent.value_type {
                Some(ValueType::StringValue(_)) => "string",
                Some(ValueType::BoolValue(_)) => "bool",
                Some(ValueType::Int64Value(_)) => "int64",
                Some(ValueType::DoubleValue(_)) => "double",
                Some(ValueType::StringListValue(_)) => "string list",
                None => "unset",
            };
            format!(
                "SET {name} TO {} was rejected by the server ({reason}, sent as {sent_type})",
                format_session_option_value(sent)
            )
        })
        .collect()
}

async fn write_batches_to_parquet(
    batches: &[RecordBatch],
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let schema = match batches.first() {
        Some(b) => b.schema(),
        None => return Ok(()),
    };
    let ctx = SessionContext::new();
    let table = MemTable::try_new(schema, vec![batches.to_vec()])?;
    ctx.register_table("__output", Arc::new(table))?;
    ctx.table("__output")
        .await?
        .write_parquet(path, DataFrameWriteOptions::new(), None)
        .await?;
    Ok(())
}

async fn decode_flight_data_stream(
    stream: tonic::Streaming<FlightData>,
) -> Result<Vec<RecordBatch>, Box<dyn std::error::Error>> {
    let mut stream = FlightRecordBatchStream::new_from_flight_data(
        stream.map_err(|e| FlightError::Tonic(Box::new(e))),
    );

    let mut batches = vec![];
    while let Some(batch) = stream.try_next().await? {
        batches.push(batch);
    }
    Ok(batches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
    use datafusion::sql::sqlparser::parser::Parser;
    use substrait::proto::{ReadRel, Rel, plan_rel, rel};

    /// Parse a CREATE TABLE statement and return its table_options.
    fn parse_with_options(sql: &str) -> CreateTableOptions {
        parse_create_table(sql).table_options
    }

    /// Parse a CREATE [EXTERNAL] TABLE statement and return the CreateTable AST.
    fn parse_create_table(sql: &str) -> CreateTable {
        let mut stmts = Parser::parse_sql(&PostgreSqlDialect {}, sql).unwrap();
        match stmts.remove(0) {
            SqlStatement::CreateTable(ct) => ct,
            _ => panic!("expected CREATE TABLE"),
        }
    }

    fn str_val(s: &str) -> StorageOptionValue {
        StorageOptionValue { value: Some(storage_option_value::Value::StringVal(s.to_string())) }
    }

    fn int_val(n: i64) -> StorageOptionValue {
        StorageOptionValue { value: Some(storage_option_value::Value::IntVal(n)) }
    }

    fn int_list_val(ns: &[i64]) -> StorageOptionValue {
        StorageOptionValue {
            value: Some(storage_option_value::Value::IntListVal(IntList {
                values: ns.to_vec(),
            })),
        }
    }

    #[test]
    fn collect_unique_keys_inline_and_table_level() {
        let create = parse_create_table(
            "CREATE TABLE t (a INT PRIMARY KEY, b INT UNIQUE, c INT, UNIQUE (a, c))",
        );
        assert_eq!(
            collect_unique_keys(&create.columns, &create.constraints),
            vec![vec![0], vec![1], vec![0, 2]]
        );
    }

    #[test]
    fn set_session_option_null_clears_without_changing_other_literal_types() {
        use crate::flight_ext::session::session_option_value::ValueType;

        for (literal, expected) in [
            ("NULL", None),
            ("8192", Some(ValueType::Int64Value(8192))),
            ("TRUE", Some(ValueType::BoolValue(true))),
            ("1.5", Some(ValueType::DoubleValue(1.5))),
            ("'NULL'", Some(ValueType::StringValue("NULL".to_string()))),
        ] {
            let sql = format!("SET morsel_max_rows TO {literal}");
            let mut statements = Parser::parse_sql(&PostgreSqlDialect {}, &sql).unwrap();
            let SqlStatement::Set(Set::SingleAssignment { values, .. }) = statements.remove(0) else {
                panic!("expected SET");
            };
            assert_eq!(infer_session_option_value(&values[0]), expected);
        }
    }

    #[test]
    fn extract_with_options_no_with_clause() {
        let opts = parse_with_options("CREATE TABLE t (x INT)");
        let map = extract_with_options(&opts).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn extract_with_options_quoted_string_value() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'device_memory')",
        );
        let map = extract_with_options(&opts).unwrap();
        assert_eq!(map["storage_kind"], str_val("device_memory"));
    }

    #[test]
    fn extract_with_options_integer_value() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'device_memory', device_id = 2)",
        );
        let map = extract_with_options(&opts).unwrap();
        assert_eq!(map["device_id"], int_val(2));
    }

    #[test]
    fn extract_with_options_unquoted_identifier_value_rejected() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = device_memory)",
        );
        let err = extract_with_options(&opts).unwrap_err();
        assert!(err.to_string().contains("device_memory"));
    }

    #[test]
    fn extract_with_options_key_is_lowercased() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (Storage_Kind = 'device_memory')",
        );
        let map = extract_with_options(&opts).unwrap();
        assert!(map.contains_key("storage_kind"), "key should be lowercased");
        assert!(!map.contains_key("Storage_Kind"));
    }

    #[test]
    fn extract_with_options_array_integer_list() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'numa_pinned_memory', numa_node_set = ARRAY[0,1,2])",
        );
        let map = extract_with_options(&opts).unwrap();
        assert_eq!(map["numa_node_set"], int_list_val(&[0, 1, 2]));
    }

    #[test]
    fn extract_with_options_duplicate_key_case_insensitive_fails() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'device_memory', Storage_Kind = 'system_memory')",
        );
        assert!(extract_with_options(&opts).is_err());
    }

    #[test]
    fn extract_with_options_multiple_keys() {
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'numa_pinned_memory', numa_node_set = ARRAY[0, 1], page_kind = 'huge2mb')",
        );
        let map = extract_with_options(&opts).unwrap();
        assert_eq!(map.len(), 3);
        assert_eq!(map["storage_kind"], str_val("numa_pinned_memory"));
        assert_eq!(map["numa_node_set"], int_list_val(&[0, 1]));
        assert_eq!(map["page_kind"], str_val("huge2mb"));
    }

    #[test]
    fn extract_with_options_rejects_parquet_file_storage_kind() {
        // Parquet-backed tables must be created via CREATE EXTERNAL TABLE, not WITH.
        let opts = parse_with_options(
            "CREATE TABLE t (x INT) WITH (storage_kind = 'parquet_file', location = '/data/t')",
        );
        let err = extract_with_options(&opts).unwrap_err();
        assert!(err.to_string().contains("CREATE EXTERNAL TABLE"));
    }

    #[test]
    fn parquet_storage_options_built_from_stored_as_and_location() {
        let create = parse_create_table(
            "CREATE EXTERNAL TABLE t (x INT) STORED AS PARQUET LOCATION '/data/t'",
        );
        let map = build_file_backed_storage_options(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("parquet_file"));
        assert_eq!(map["location"], str_val("/data/t"));
    }

    #[test]
    fn parquet_missing_location_fails() {
        let create = parse_create_table("CREATE EXTERNAL TABLE t (x INT) STORED AS PARQUET");
        assert!(build_file_backed_storage_options(&create).is_err());
    }

    #[test]
    fn parquet_non_parquet_format_fails() {
        let create =
            parse_create_table("CREATE EXTERNAL TABLE t (x INT) STORED AS ORC LOCATION '/data/t'");
        assert!(build_file_backed_storage_options(&create).is_err());
    }

    #[test]
    fn stored_as_parquet_without_external_is_accepted() {
        // EXTERNAL is optional: STORED AS PARQUET + LOCATION is parquet-backed either way.
        let create =
            parse_create_table("CREATE TABLE t (x INT) STORED AS PARQUET LOCATION '/data/t'");
        let map = storage_options_for_create_table(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("parquet_file"));
        assert_eq!(map["location"], str_val("/data/t"));
    }

    #[test]
    fn external_stored_as_parquet_dispatches_to_parquet_file() {
        let create = parse_create_table(
            "CREATE EXTERNAL TABLE t (x INT) STORED AS PARQUET LOCATION '/data/t'",
        );
        let map = storage_options_for_create_table(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("parquet_file"));
        assert_eq!(map["location"], str_val("/data/t"));
    }

    #[test]
    fn location_without_stored_as_fails() {
        // A file-backed clause (LOCATION) still routes to the parquet builder, which
        // rejects it for lacking STORED AS PARQUET rather than silently ignoring it.
        let create = parse_create_table("CREATE TABLE t (x INT) LOCATION '/data/t'");
        assert!(storage_options_for_create_table(&create).is_err());
    }

    #[test]
    fn plain_create_table_uses_with_options() {
        let create = parse_create_table("CREATE TABLE t (x INT) WITH (storage_kind = 'numa_memory')");
        let map = storage_options_for_create_table(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("numa_memory"));
    }

    // The following exercise the non-EXTERNAL spellings, where format/location live only in
    // hive_formats (the flat fields are empty) -- they guard against reintroducing a flat-field
    // dependency in the parquet builder.

    #[test]
    fn stored_as_parquet_clause_order_independent() {
        // LOCATION before STORED AS, no EXTERNAL.
        let create =
            parse_create_table("CREATE TABLE t (x INT) LOCATION '/data/t' STORED AS PARQUET");
        let map = storage_options_for_create_table(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("parquet_file"));
        assert_eq!(map["location"], str_val("/data/t"));
    }

    #[test]
    fn create_or_replace_stored_as_parquet_without_external() {
        let create = parse_create_table(
            "CREATE OR REPLACE TABLE t (x INT) STORED AS PARQUET LOCATION '/data/t'",
        );
        let map = storage_options_for_create_table(&create).unwrap();
        assert_eq!(map["storage_kind"], str_val("parquet_file"));
        assert_eq!(map["location"], str_val("/data/t"));
    }

    #[test]
    fn non_parquet_format_without_external_fails() {
        // Format is read from hive_formats on the reject path too.
        let create = parse_create_table("CREATE TABLE t (x INT) STORED AS ORC LOCATION '/data/t'");
        assert!(storage_options_for_create_table(&create).is_err());
    }

    /// Descend a Substrait relation chain to the first `ReadRel`, reporting
    /// whether a `FilterRel` was seen on the way down.
    fn find_read(rel: &Rel, saw_filter: bool) -> Option<(&ReadRel, bool)> {
        match rel.rel_type.as_ref()? {
            rel::RelType::Read(read) => Some((read, saw_filter)),
            rel::RelType::Filter(filter) => find_read(filter.input.as_ref()?, true),
            rel::RelType::Project(project) => find_read(project.input.as_ref()?, saw_filter),
            _ => None,
        }
    }

    #[test]
    fn sql_predicate_reaches_read_rel_filter() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_quantity", DataType::Float64, false),
        ]));
        let ctx = SessionContext::new();
        ctx.register_table(
            "lineitem",
            Arc::new(SchemaOnlyTable { schema, row_count: Some(1000) }),
        )
        .unwrap();

        let runtime = tokio::runtime::Runtime::new().unwrap();
        let plan = runtime.block_on(async {
            let df = ctx
                .sql("SELECT l_orderkey FROM lineitem WHERE l_quantity < 24")
                .await
                .unwrap();
            let logical = df.into_optimized_plan().unwrap();
            to_substrait_plan(&logical, &ctx.state()).unwrap()
        });

        let root = match plan.relations[0].rel_type.as_ref().unwrap() {
            plan_rel::RelType::Root(root) => root.input.as_ref().unwrap(),
            plan_rel::RelType::Rel(rel) => rel,
        };
        let (read, saw_filter) = find_read(root, false).expect("plan should contain a ReadRel");

        // The pruning hint the engine lowers into a read task's partial filter.
        assert!(
            read.filter.is_some(),
            "ReadRel.filter must carry the pushed predicate"
        );
        // Pushdown is Inexact, so exact filtering remains the FilterRel's job.
        assert!(saw_filter, "FilterRel above the read must be retained");
    }

    fn rejected(value: i32) -> crate::flight_ext::session::set_session_options_result::Error {
        crate::flight_ext::session::set_session_options_result::Error { value }
    }

    #[test]
    fn rejected_session_options_none_when_accepted() {
        use crate::flight_ext::session::{SessionOptionValue, session_option_value::ValueType};
        let sent = SessionOptionValue { value_type: Some(ValueType::BoolValue(true)) };
        let errors = std::collections::HashMap::new();
        assert!(rejected_session_options(&errors, &sent).is_empty());
    }

    #[test]
    fn rejected_session_options_invalid_value() {
        use crate::flight_ext::session::{SessionOptionValue, session_option_value::ValueType};
        use crate::flight_ext::session::set_session_options_result::ERROR_VALUE_INVALID_VALUE;
        // A boolean option set with an integer literal, e.g. `SET use_cpu_compression TO 1`.
        let sent = SessionOptionValue { value_type: Some(ValueType::Int64Value(1)) };
        let errors = std::collections::HashMap::from([(
            "use_cpu_compression".to_string(),
            rejected(ERROR_VALUE_INVALID_VALUE),
        )]);
        assert_eq!(
            rejected_session_options(&errors, &sent),
            vec![
                "SET use_cpu_compression TO 1 was rejected by the server (invalid value, sent \
                 as int64)"
                    .to_string()
            ]
        );
    }

    #[test]
    fn rejected_session_options_invalid_name() {
        use crate::flight_ext::session::{SessionOptionValue, session_option_value::ValueType};
        use crate::flight_ext::session::set_session_options_result::ERROR_VALUE_INVALID_NAME;
        let sent = SessionOptionValue { value_type: Some(ValueType::Int64Value(4)) };
        let errors = std::collections::HashMap::from([(
            "num_wrokers".to_string(),
            rejected(ERROR_VALUE_INVALID_NAME),
        )]);
        let rejections = rejected_session_options(&errors, &sent);
        assert_eq!(rejections.len(), 1);
        assert!(rejections[0].starts_with("SET num_wrokers TO 4 was rejected"));
        assert!(rejections[0].contains("(unknown option name, sent as int64)"));
    }

    #[test]
    fn set_session_options_result_roundtrip() {
        use crate::flight_ext::session::SetSessionOptionsResult;
        use crate::flight_ext::session::set_session_options_result::ERROR_VALUE_INVALID_VALUE;
        use prost::Message;
        let result = SetSessionOptionsResult {
            errors: std::collections::HashMap::from([(
                "use_cpu_compression".to_string(),
                rejected(ERROR_VALUE_INVALID_VALUE),
            )]),
        };
        let decoded = SetSessionOptionsResult::decode(result.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, result);
        // An empty body (no rejected options) decodes to no errors.
        assert!(SetSessionOptionsResult::decode(&[][..]).unwrap().errors.is_empty());
    }

    /// Run `parse_copy` on one COPY statement, returning its format and whether it is a COPY TO.
    fn copy_format(sql: &str) -> Result<(CopyFormat, bool), String> {
        let statements = Parser::parse_sql(&PostgreSqlDialect {}, sql).expect("SQL parses");
        let SqlStatement::Copy {
            source,
            to,
            target,
            options,
            legacy_options,
            values,
        } = &statements[0]
        else {
            panic!("expected a COPY statement: {sql}");
        };
        parse_copy(source, *to, target, options, legacy_options, values).map(|c| (c.format, c.to))
    }

    #[test]
    fn copy_accepts_table_from_and_to_path() {
        assert_eq!(copy_format("COPY t FROM '/d'"), Ok((CopyFormat::Parquet, false)));
        assert_eq!(
            copy_format("COPY t FROM '/d' (FORMAT parquet)"),
            Ok((CopyFormat::Parquet, false))
        );
        assert_eq!(
            copy_format("COPY t FROM '/d' (FORMAT snapshot)"),
            Ok((CopyFormat::Snapshot, false))
        );
        assert_eq!(
            copy_format("COPY t TO '/d' (FORMAT snapshot)"),
            Ok((CopyFormat::Snapshot, true))
        );
    }

    #[test]
    fn copy_rejects_parts_it_would_ignore() {
        for sql in [
            "COPY t TO '/d' (FORMAT parquet)",
            "COPY t TO '/d'",
            "COPY (SELECT 1) TO '/d' (FORMAT snapshot)",
            "COPY t (a) TO '/d' (FORMAT snapshot)",
            "COPY t TO STDOUT (FORMAT snapshot)",
            "COPY t (a, b) FROM '/d'",
            "COPY t FROM PROGRAM 'cat /d'",
            "COPY t FROM '/d' (FORMAT parquet, HEADER true)",
            "COPY t FROM '/d' (FORMAT parquet, FORMAT snapshot)",
            "COPY t FROM '/d' (FORMAT csv)",
            "COPY t FROM '/d' CSV",
        ] {
            assert!(copy_format(sql).is_err(), "should be rejected: {sql}");
        }
    }

    #[test]
    fn single_char_sql_type_detection() {
        let columns = parse_create_table(
            "CREATE TABLE t (a CHAR(1), b CHAR(2), c CHAR, d VARCHAR(1), e TINYINT, f TEXT)",
        )
        .columns;
        let flags: Vec<bool> = columns.iter().map(|c| is_single_char_sql_type(&c.data_type)).collect();
        assert_eq!(flags, vec![true, false, false, false, false, false]);
    }

    #[test]
    fn character_spelling_does_not_plan() {
        // `is_single_char_sql_type` only knows `CHAR(1)` because DataFusion rejects `CHARACTER(n)`
        // before the declared type is looked at. If a DataFusion upgrade accepts it, such a column
        // would silently become a plain string, so this test must fail and be revisited.
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let ctx = SessionContext::new();
        let result = runtime.block_on(ctx.sql("CREATE TABLE t (a CHARACTER(1))"));
        assert!(result.is_err(), "DataFusion now plans CHARACTER(1)");
    }

    #[test]
    fn create_table_marks_only_single_char_columns() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let sql = "CREATE TABLE t (a CHAR(1), b CHAR(2), c TINYINT, d VARCHAR)";
        let create = parse_create_table(sql);
        let ctx = SessionContext::new();
        let planned: SchemaRef = runtime.block_on(async {
            ctx.sql(sql).await.unwrap();
            Arc::new(ctx.table("t").await.unwrap().schema().as_arrow().clone())
        });
        let marked = mark_single_char_columns(&planned, &create.columns);

        let flags: Vec<bool> = marked
            .fields()
            .iter()
            .map(|f| crate::substrait_ext::types::is_single_char_field(f))
            .collect();
        assert_eq!(flags, vec![true, false, false, false]);
        // Only metadata changes: the Arrow types stay the same.
        let types = |s: &SchemaRef| s.fields().iter().map(|f| f.data_type().clone()).collect::<Vec<_>>();
        assert_eq!(types(&marked), types(&planned));
    }

    #[test]
    fn single_char_column_predicates_plan_without_cast() {
        // A CHAR(1) column is reported to the planner as a plain string, so comparisons with
        // string literals plan as string comparisons for every operator.
        let schema = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Utf8, false),
            Field::new("k", DataType::Int64, false),
        ]));
        let ctx = SessionContext::new();
        ctx.register_table("t", Arc::new(SchemaOnlyTable { schema, row_count: Some(10) }))
            .unwrap();

        let runtime = tokio::runtime::Runtime::new().unwrap();
        for predicate in ["flag = 'R'", "flag <> 'R'", "flag IN ('R', 'A')", "flag > 'A'"] {
            let plan = runtime
                .block_on(async {
                    let df = ctx.sql(&format!("SELECT k FROM t WHERE {predicate}")).await?;
                    df.into_optimized_plan()
                })
                .unwrap_or_else(|e| panic!("planning `{predicate}` failed: {e}"));
            assert!(
                !plan.display_indent().to_string().contains("CAST"),
                "unexpected cast for `{predicate}`: {}",
                plan.display_indent()
            );
        }
    }
}
