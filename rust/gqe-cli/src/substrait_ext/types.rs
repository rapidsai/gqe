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

//! Conversion between Arrow schemas/types and Substrait `NamedStruct`/`Type`.

use arrow::datatypes::{DataType, Field, Schema};
use std::collections::HashMap;
use substrait::proto::r#type::{self, Kind, Nullability};
use substrait::proto::{self, NamedStruct};

/// Arrow field metadata key marking a string column as a `CHAR(1)` column: a one-character
/// string that the engine stores as one byte. The value is [`SINGLE_CHAR_METADATA_VALUE`].
///
/// Arrow has no fixed-length string type, so `CREATE TABLE` marks the planned schema with this
/// metadata, and [`schema_to_named_struct`] encodes a marked field as a Substrait `fixed_char`
/// type with length 1. The marker never leaves the client: the server reports a `CHAR(1)` column
/// as a plain string, and takes the types of a `COPY` from its catalog.
pub const SINGLE_CHAR_METADATA_KEY: &str = "gqe.single_char";

/// Value stored under [`SINGLE_CHAR_METADATA_KEY`].
pub const SINGLE_CHAR_METADATA_VALUE: &str = "true";

/// Whether an Arrow type is one of the string types.
pub fn is_string_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

/// Whether an Arrow field is marked as a `CHAR(1)` column.
pub fn is_single_char_field(field: &Field) -> bool {
    is_string_type(field.data_type())
        && field.metadata().get(SINGLE_CHAR_METADATA_KEY).map(String::as_str)
            == Some(SINGLE_CHAR_METADATA_VALUE)
}

/// Return `field` with the `CHAR(1)` marker set.
pub fn mark_single_char(field: Field) -> Field {
    let mut metadata: HashMap<String, String> = field.metadata().clone().into();
    metadata.insert(
        SINGLE_CHAR_METADATA_KEY.to_string(),
        SINGLE_CHAR_METADATA_VALUE.to_string(),
    );
    field.with_metadata(metadata)
}

/// Convert an Arrow `Schema` to a Substrait `NamedStruct`.
pub fn schema_to_named_struct(schema: &Schema) -> NamedStruct {
    let names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    let types: Vec<proto::Type> = schema
        .fields()
        .iter()
        .map(|f| {
            if is_single_char_field(f) {
                single_char_substrait_type(f.is_nullable())
            } else {
                arrow_to_substrait_type(f.data_type(), f.is_nullable())
            }
        })
        .collect();

    NamedStruct {
        names,
        r#struct: Some(r#type::Struct {
            types,
            type_variation_reference: 0,
            nullability: Nullability::Required as i32,
        }),
    }
}

/// Convert a Substrait `NamedStruct` to an Arrow `Schema`.
pub fn named_struct_to_schema(ns: &NamedStruct) -> Result<Schema, String> {
    let st = ns.r#struct.as_ref().ok_or("NamedStruct has no struct")?;

    if ns.names.len() != st.types.len() {
        return Err(format!(
            "NamedStruct name count ({}) != type count ({})",
            ns.names.len(),
            st.types.len()
        ));
    }

    let mut fields = vec![];
    for (name, ty) in ns.names.iter().zip(st.types.iter()) {
        let (dt, nullable) = substrait_type_to_arrow(ty)?;
        fields.push(Field::new(name, dt, nullable));
    }
    Ok(Schema::new(fields))
}

/// The Substrait type for a `CHAR(1)` column.
fn single_char_substrait_type(nullable: bool) -> proto::Type {
    proto::Type {
        kind: Some(Kind::FixedChar(r#type::FixedChar {
            length: 1,
            type_variation_reference: 0,
            nullability: if nullable {
                Nullability::Nullable as i32
            } else {
                Nullability::Required as i32
            },
        })),
    }
}

/// Convert an Arrow `DataType` + nullable flag to a Substrait `Type`.
fn arrow_to_substrait_type(dt: &DataType, nullable: bool) -> proto::Type {
    let nullability = if nullable {
        Nullability::Nullable as i32
    } else {
        Nullability::Required as i32
    };

    let kind = match dt {
        DataType::Boolean => Kind::Bool(r#type::Boolean {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Int8 => Kind::I8(r#type::I8 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Int16 => Kind::I16(r#type::I16 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Int32 => Kind::I32(r#type::I32 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Int64 => Kind::I64(r#type::I64 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Float32 => Kind::Fp32(r#type::Fp32 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Float64 => Kind::Fp64(r#type::Fp64 {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Kind::String(r#type::String {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Date32 => Kind::Date(r#type::Date {
            type_variation_reference: 0,
            nullability,
        }),
        DataType::Decimal128(precision, scale) => Kind::Decimal(r#type::Decimal {
            precision: *precision as i32,
            scale: *scale as i32,
            type_variation_reference: 0,
            nullability,
        }),
        other => panic!("Unsupported Arrow type for Substrait encoding: {other:?}"),
    };

    proto::Type { kind: Some(kind) }
}

/// Convert a Substrait `Type` to an Arrow `DataType` and nullable flag.
fn substrait_type_to_arrow(ty: &proto::Type) -> Result<(DataType, bool), String> {
    let kind = ty.kind.as_ref().ok_or("Substrait type has no kind")?;

    let (dt, nullability_i32) = match kind {
        Kind::Bool(t) => (DataType::Boolean, t.nullability),
        Kind::I8(t) => (DataType::Int8, t.nullability),
        Kind::I16(t) => (DataType::Int16, t.nullability),
        Kind::I32(t) => (DataType::Int32, t.nullability),
        Kind::I64(t) => (DataType::Int64, t.nullability),
        Kind::Fp32(t) => (DataType::Float32, t.nullability),
        Kind::Fp64(t) => (DataType::Float64, t.nullability),
        Kind::String(t) => (DataType::Utf8, t.nullability),
        Kind::Varchar(t) => (DataType::Utf8, t.nullability),
        Kind::FixedChar(t) => (DataType::Utf8, t.nullability),
        Kind::Date(t) => (DataType::Date32, t.nullability),
        Kind::Decimal(t) => (
            DataType::Decimal128(t.precision as u8, t.scale as i8),
            t.nullability,
        ),
        Kind::Struct(t) => {
            let mut fields = vec![];
            for (i, sub_ty) in t.types.iter().enumerate() {
                let (sub_dt, sub_nullable) = substrait_type_to_arrow(sub_ty)?;
                fields.push(Field::new(format!("field_{i}"), sub_dt, sub_nullable));
            }
            (DataType::Struct(fields.into()), t.nullability)
        }
        other => return Err(format!("Unsupported Substrait type: {other:?}")),
    };

    let nullable = nullability_i32 != Nullability::Required as i32;
    Ok((dt, nullable))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind_of(ns: &NamedStruct, i: usize) -> &Kind {
        ns.r#struct.as_ref().unwrap().types[i].kind.as_ref().unwrap()
    }

    #[test]
    fn single_char_field_is_encoded_as_fixed_char_one() {
        let schema = Schema::new(vec![
            mark_single_char(Field::new("flag", DataType::Utf8, false)),
            Field::new("name", DataType::Utf8, true),
            Field::new("tiny", DataType::Int8, false),
        ]);
        let ns = schema_to_named_struct(&schema);

        match kind_of(&ns, 0) {
            Kind::FixedChar(t) => {
                assert_eq!(t.length, 1);
                assert_eq!(t.nullability, Nullability::Required as i32);
            }
            other => panic!("expected fixed_char, got {other:?}"),
        }
        assert!(matches!(kind_of(&ns, 1), Kind::String(_)));
        assert!(matches!(kind_of(&ns, 2), Kind::I8(_)));
    }

    #[test]
    fn fixed_char_one_decodes_as_plain_string() {
        // The server reports a CHAR(1) column as a plain string, and so does the decoder that the
        // mock server uses for the types of a CREATE TABLE.
        let schema = Schema::new(vec![
            mark_single_char(Field::new("flag", DataType::Utf8, true)),
            Field::new("name", DataType::Utf8, true),
            Field::new("tiny", DataType::Int8, false),
        ]);
        let decoded = named_struct_to_schema(&schema_to_named_struct(&schema)).unwrap();

        assert_eq!(decoded.field(0).data_type(), &DataType::Utf8);
        assert!(decoded.field(0).is_nullable());
        assert!(!is_single_char_field(decoded.field(0)));
        assert_eq!(decoded.field(1).data_type(), &DataType::Utf8);
        // A numeric TINYINT is never a single-character column.
        assert_eq!(decoded.field(2).data_type(), &DataType::Int8);
    }

    #[test]
    fn single_char_marker_applies_to_every_string_type() {
        for data_type in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            let schema = Schema::new(vec![mark_single_char(Field::new("flag", data_type, false))]);
            assert!(matches!(
                kind_of(&schema_to_named_struct(&schema), 0),
                Kind::FixedChar(t) if t.length == 1
            ));
        }
    }

    #[test]
    fn marker_is_ignored_on_non_string_fields() {
        let field = mark_single_char(Field::new("tiny", DataType::Int8, false));
        assert!(!is_single_char_field(&field));
        let ns = schema_to_named_struct(&Schema::new(vec![field]));
        assert!(matches!(kind_of(&ns, 0), Kind::I8(_)));
    }

    #[test]
    fn longer_fixed_char_decodes_as_plain_string() {
        let ns = NamedStruct {
            names: vec!["code".to_string()],
            r#struct: Some(r#type::Struct {
                types: vec![proto::Type {
                    kind: Some(Kind::FixedChar(r#type::FixedChar {
                        length: 3,
                        type_variation_reference: 0,
                        nullability: Nullability::Required as i32,
                    })),
                }],
                type_variation_reference: 0,
                nullability: Nullability::Required as i32,
            }),
        };
        let schema = named_struct_to_schema(&ns).unwrap();
        assert_eq!(schema.field(0).data_type(), &DataType::Utf8);
        assert!(!is_single_char_field(schema.field(0)));
    }
}
