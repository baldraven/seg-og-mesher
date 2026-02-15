//! Shared helpers for writing Geogram binary chunks.

use std::io::{Result, Write};

pub fn write_chunk_header<W: Write>(writer: &mut W, code: &[u8; 4], size: u64) -> Result<()> {
    writer.write_all(code)?;
    writer.write_all(&size.to_le_bytes())?;
    Ok(())
}

pub fn write_string<W: Write>(writer: &mut W, s: &str) -> Result<()> {
    writer.write_all(&(s.len() as u32).to_le_bytes())?;
    writer.write_all(s.as_bytes())?;
    Ok(())
}

pub fn write_head<W: Write>(writer: &mut W) -> Result<()> {
    // HEAD("GEOGRAM", "1.0")
    write_chunk_header(writer, b"HEAD", 4 + 7 + 4 + 3)?;
    write_string(writer, "GEOGRAM")?;
    write_string(writer, "1.0")?;
    Ok(())
}

pub fn write_atts<W: Write>(writer: &mut W, place: &str, count: u32) -> Result<()> {
    write_chunk_header(writer, b"ATTS", 4 + place.len() as u64 + 4)?;
    write_string(writer, place)?;
    writer.write_all(&count.to_le_bytes())?;
    Ok(())
}

pub fn write_attr_header<W: Write>(
    writer: &mut W,
    place: &str,
    attr_name: &str,
    dtype: &str,
    item_size: u32,
    item_arity: u32,
    item_count: usize,
) -> Result<()> {
    let payload_bytes = item_size as u64 * item_arity as u64 * item_count as u64;
    let chunk_size = (4 + place.len()) as u64
        + (4 + attr_name.len()) as u64
        + (4 + dtype.len()) as u64
        + 4
        + 4
        + payload_bytes;

    write_chunk_header(writer, b"ATTR", chunk_size)?;
    write_string(writer, place)?;
    write_string(writer, attr_name)?;
    write_string(writer, dtype)?;
    writer.write_all(&item_size.to_le_bytes())?;
    writer.write_all(&item_arity.to_le_bytes())?;
    Ok(())
}
