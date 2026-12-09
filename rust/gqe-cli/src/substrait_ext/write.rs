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

//! Substrait encoding and decoding for Write relations (COPY FROM and COPY TO).

use std::str::FromStr;

use arrow::datatypes::Schema;
use pbjson_types::Any;
use prost::{Message, Name};
use substrait::proto::read_rel::local_files::FileOrFiles;
use substrait::proto::read_rel::local_files::file_or_files::{
    FileFormat, ParquetReadOptions, PathType,
};
use substrait::proto::read_rel::{self, LocalFiles};
use substrait::proto::write_rel::{CreateMode, OutputMode, WriteOp, WriteType};
use substrait::proto::{
    self, ExtensionObject, NamedObjectWrite, Plan, PlanRel, ReadRel, Rel, WriteRel, plan_rel, rel,
    rel_common,
};

use super::types::schema_to_named_struct;
use crate::gqe::proto::{SnapshotReadOptions, SnapshotWriteOptions};

/// Source format of a COPY FROM statement, from its `FORMAT` option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyFormat {
    /// A Parquet file or directory.
    Parquet,
    /// A GQE in-memory table snapshot. The path is the one given to `COPY ... TO`.
    Snapshot,
}

impl FromStr for CopyFormat {
    type Err = String;

    fn from_str(format: &str) -> Result<Self, Self::Err> {
        match format.to_ascii_lowercase().as_str() {
            "parquet" => Ok(Self::Parquet),
            "snapshot" => Ok(Self::Snapshot),
            other => Err(format!(
                "Unsupported COPY format '{other}', expected parquet or snapshot"
            )),
        }
    }
}

/// Encode a COPY FROM statement as a serialized Substrait `Plan`.
pub fn encode_copy_from(
    table_name: &str,
    file_path: &str,
    format: CopyFormat,
    schema: &Schema,
) -> Vec<u8> {
    let named_struct = schema_to_named_struct(schema);
    let file_format = match format {
        CopyFormat::Parquet => FileFormat::Parquet(ParquetReadOptions {}),
        CopyFormat::Snapshot => FileFormat::Extension(Any {
            type_url: SnapshotReadOptions::type_url(),
            value: SnapshotReadOptions {}.encode_to_vec().into(),
        }),
    };

    let read = ReadRel {
        common: None,
        base_schema: Some(named_struct.clone()),
        filter: None,
        best_effort_filter: None,
        projection: None,
        advanced_extension: None,
        read_type: Some(read_rel::ReadType::LocalFiles(LocalFiles {
            items: vec![FileOrFiles {
                partition_index: 0,
                start: 0,
                length: 0,
                path_type: Some(PathType::UriPath(file_path.to_string())),
                file_format: Some(file_format),
            }],
            advanced_extension: None,
        })),
    };

    let write = WriteRel {
        write_type: Some(WriteType::NamedTable(NamedObjectWrite {
            names: vec![table_name.to_string()],
            advanced_extension: None,
        })),
        table_schema: Some(named_struct),
        op: WriteOp::Insert as i32,
        input: Some(Box::new(Rel {
            rel_type: Some(rel::RelType::Read(Box::new(read))),
        })),
        output: OutputMode::NoOutput as i32,
        common: None,
        advanced_extension: None,
        create_mode: 0,
    };
    encode_write_plan(write)
}

/// Encode `COPY <table> TO '<path>' (FORMAT snapshot)` as a serialized Substrait `Plan`.
///
/// A CTAS `WriteRel` whose `extension_table` carries the snapshot path, with a read of the whole
/// named table as its input. The server matches the read rather than executing it, and exports
/// the table's stored compressed row groups.
pub fn encode_copy_to_snapshot(table_name: &str, path: &str, schema: &Schema) -> Vec<u8> {
    let named_struct = schema_to_named_struct(schema);
    let options = SnapshotWriteOptions {
        output_directory: path.to_string(),
    };

    let read = ReadRel {
        common: None,
        base_schema: Some(named_struct.clone()),
        filter: None,
        best_effort_filter: None,
        projection: None,
        advanced_extension: None,
        read_type: Some(read_rel::ReadType::NamedTable(read_rel::NamedTable {
            names: vec![table_name.to_string()],
            advanced_extension: None,
        })),
    };

    let write = WriteRel {
        write_type: Some(WriteType::ExtensionTable(ExtensionObject {
            detail: Some(Any {
                type_url: SnapshotWriteOptions::type_url(),
                value: options.encode_to_vec().into(),
            }),
        })),
        table_schema: Some(named_struct),
        op: WriteOp::Ctas as i32,
        input: Some(Box::new(Rel {
            rel_type: Some(rel::RelType::Read(Box::new(read))),
        })),
        output: OutputMode::NoOutput as i32,
        common: None,
        advanced_extension: None,
        create_mode: CreateMode::ErrorIfExists as i32,
    };
    encode_write_plan(write)
}

/// Wrap a `WriteRel` in a serialized Substrait `Plan`.
fn encode_write_plan(write: WriteRel) -> Vec<u8> {
    let plan = Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Rel(Rel {
                rel_type: Some(rel::RelType::Write(Box::new(write))),
            })),
        }],
        ..Default::default()
    };

    let mut buf = Vec::new();
    plan.encode(&mut buf)
        .expect("Substrait plan encoding failed");
    buf
}

/// Decoded contents of a Substrait `WriteRel` (COPY FROM).
pub struct DecodedCopyFrom {
    pub table_name: String,
    pub file_path: String,
    pub format: CopyFormat,
}

/// Decode a Substrait `WriteRel` into its components.
///
/// Only supports INSERT with a `ReadRel(LocalFiles)` input holding one item
/// (i.e. COPY FROM a local parquet file/directory or snapshot path). Anything else in the
/// request would change what is loaded, so it is rejected instead of ignored.
pub fn decode_copy_from(write: &proto::WriteRel) -> Result<DecodedCopyFrom, String> {
    let op = WriteOp::try_from(write.op).map_err(|_| format!("Unknown write op: {}", write.op))?;
    if op != WriteOp::Insert {
        return Err(format!("Write operation not supported: {op:?}"));
    }
    if write.create_mode != CreateMode::Unspecified as i32 {
        return Err("WriteRel create_mode is not supported".into());
    }
    if write.output == OutputMode::ModifiedRecords as i32 {
        return Err("Returning modified records is not supported".into());
    }

    let table_name = match &write.write_type {
        Some(WriteType::NamedTable(named)) => match named.names.as_slice() {
            [name] => name.clone(),
            _ => return Err("WriteRel NamedTable must have exactly one name".into()),
        },
        _ => return Err("WriteRel has no named table write type".into()),
    };

    let input = write.input.as_ref().ok_or("WriteRel has no input")?;

    let (file_path, format) = match &input.rel_type {
        Some(rel::RelType::Read(read_rel)) => match &read_rel.read_type {
            Some(read_rel::ReadType::LocalFiles(local_files)) => {
                // best_effort_filter may be ignored: the producer applies it as well.
                let has_emit = matches!(
                    read_rel.common.as_ref().and_then(|c| c.emit_kind.as_ref()),
                    Some(rel_common::EmitKind::Emit(_))
                );
                if read_rel.filter.is_some() || read_rel.projection.is_some() || has_emit {
                    return Err("Filters and projections on the input are not supported".into());
                }
                let [item] = local_files.items.as_slice() else {
                    return Err("LocalFiles must have exactly one item".into());
                };
                if item.start != 0 || item.length != 0 {
                    return Err("Reading part of a file is not supported".into());
                }
                let file_path = match &item.path_type {
                    Some(PathType::UriPath(p) | PathType::UriFile(p) | PathType::UriFolder(p)) => {
                        p.clone()
                    }
                    other => return Err(format!("Unsupported path type: {other:?}")),
                };
                let format = match &item.file_format {
                    Some(FileFormat::Parquet(_)) => CopyFormat::Parquet,
                    Some(FileFormat::Extension(any))
                        if any.type_url == SnapshotReadOptions::type_url() =>
                    {
                        CopyFormat::Snapshot
                    }
                    other => return Err(format!("Unsupported file format: {other:?}")),
                };
                (file_path, format)
            }
            other => return Err(format!("Expected LocalFiles read type, got: {other:?}")),
        },
        other => {
            return Err(format!(
                "Expected ReadRel input for WriteRel, got: {other:?}"
            ));
        }
    };

    Ok(DecodedCopyFrom {
        table_name,
        file_path,
        format,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field};

    fn round_trip(format: CopyFormat) -> DecodedCopyFrom {
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let bytes = encode_copy_from("t", "/data", format, &schema);
        let plan = Plan::decode(bytes.as_slice()).expect("plan decodes");
        let Some(plan_rel::RelType::Rel(Rel {
            rel_type: Some(rel::RelType::Write(write)),
        })) = &plan.relations[0].rel_type
        else {
            panic!("expected a WriteRel");
        };
        decode_copy_from(write).expect("WriteRel decodes")
    }

    #[test]
    fn copy_format_round_trips() {
        for format in [CopyFormat::Parquet, CopyFormat::Snapshot] {
            let decoded = round_trip(format);
            assert_eq!(decoded.table_name, "t");
            assert_eq!(decoded.file_path, "/data");
            assert_eq!(decoded.format, format);
        }
    }

    #[test]
    fn unknown_copy_format_is_rejected() {
        assert_eq!("SNAPSHOT".parse::<CopyFormat>(), Ok(CopyFormat::Snapshot));
        assert!("csv".parse::<CopyFormat>().is_err());
    }

    fn read_of(write: &mut WriteRel) -> &mut ReadRel {
        match write.input.as_mut().and_then(|input| input.rel_type.as_mut()) {
            Some(rel::RelType::Read(read)) => &mut **read,
            _ => panic!("expected a ReadRel input"),
        }
    }

    fn items_of(write: &mut WriteRel) -> &mut Vec<FileOrFiles> {
        match read_of(write).read_type.as_mut() {
            Some(read_rel::ReadType::LocalFiles(files)) => &mut files.items,
            _ => panic!("expected LocalFiles"),
        }
    }

    #[test]
    fn decode_rejects_parts_it_would_ignore() {
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let bytes = encode_copy_from("t", "/data", CopyFormat::Parquet, &schema);
        let plan = Plan::decode(bytes.as_slice()).expect("plan decodes");
        let Some(plan_rel::RelType::Rel(Rel {
            rel_type: Some(rel::RelType::Write(write)),
        })) = plan.relations[0].rel_type.clone()
        else {
            panic!("expected a WriteRel");
        };
        assert!(decode_copy_from(&write).is_ok());

        let cases: Vec<(&str, fn(&mut WriteRel))> = vec![
            ("create mode", |w| w.create_mode = CreateMode::ReplaceIfExists as i32),
            ("modified records", |w| w.output = OutputMode::ModifiedRecords as i32),
            ("multi-part name", |w| {
                if let Some(WriteType::NamedTable(named)) = &mut w.write_type {
                    named.names.push("t2".into());
                }
            }),
            ("second file", |w| {
                let items = items_of(w);
                items.push(items[0].clone());
            }),
            ("byte range", |w| items_of(w)[0].length = 10),
            ("filter", |w| read_of(w).filter = Some(Box::default())),
            ("projection", |w| read_of(w).projection = Some(Default::default())),
        ];
        for (name, mutate) in cases {
            let mut rejected = (*write).clone();
            mutate(&mut rejected);
            assert!(decode_copy_from(&rejected).is_err(), "should be rejected: {name}");
        }
    }

    #[test]
    fn copy_to_snapshot_encodes_a_ctas_of_the_named_table() {
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        let bytes = encode_copy_to_snapshot("t", "/snapshots/t-v1", &schema);
        let plan = Plan::decode(bytes.as_slice()).expect("plan decodes");
        let Some(plan_rel::RelType::Rel(Rel {
            rel_type: Some(rel::RelType::Write(mut write)),
        })) = plan.relations[0].rel_type.clone()
        else {
            panic!("expected a WriteRel");
        };

        assert_eq!(write.op, WriteOp::Ctas as i32);
        assert_eq!(write.create_mode, CreateMode::ErrorIfExists as i32);
        assert_eq!(write.output, OutputMode::NoOutput as i32);
        let Some(WriteType::ExtensionTable(ExtensionObject {
            detail: Some(detail),
        })) = &write.write_type
        else {
            panic!("expected an extension_table destination");
        };
        assert_eq!(detail.type_url, SnapshotWriteOptions::type_url());
        let options = SnapshotWriteOptions::decode(detail.value.as_ref()).expect("options decode");
        assert_eq!(options.output_directory, "/snapshots/t-v1");
        match read_of(&mut write).read_type.as_ref() {
            Some(read_rel::ReadType::NamedTable(table)) => assert_eq!(table.names, ["t"]),
            other => panic!("expected a named-table read, got {other:?}"),
        }

        // An export is not an import, so the COPY FROM decoder refuses it.
        assert!(decode_copy_from(&write).is_err());
    }
}
