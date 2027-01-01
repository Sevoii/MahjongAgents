// SPDX-License-Identifier: GPL-3.0-or-later
//! `oracle_dump <out.bin> <game.jsonl>...`: every v4 decision of every seat, for `scripts/oracle/EpsilonOracle.java` to
//! compare with what Epsilon v4.0 itself sees and computes.
//!
//! Per decision, little-endian: i32 game, seat, events applied, legal actions, forced (1: a single move, no record), then the
//! action codes; unless forced also i32 longs, the observation record, i32 bytes and the view block.
use epsilon_rs::input::schema::Generation;
use epsilon_rs::service::{Service, StepOptions};
use serde_json::Value;
use std::io::{BufWriter, Write};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut out = BufWriter::new(std::fs::File::create(args.next().expect("output file")).unwrap());
    let (mut decisions, mut errors) = (0, 0);
    for (game, file) in args.enumerate() {
        let text = std::fs::read_to_string(&file).unwrap();
        let events: Vec<Value> = text.lines().filter(|l| !l.is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        for seat in 0..4 {
            let mut service = Service::of(Generation::V4);
            service.open("s", seat, true, false).unwrap();
            for (i, event) in events.iter().enumerate() {
                let r = service.step_stream("s", std::slice::from_ref(event), &StepOptions::default());
                if r.kind == "error" {
                    errors += 1;
                    eprintln!("{file} seat {seat} event {i}: {:?}", r.error);
                }
                let Some(legal) = r.legal else { continue };
                let mut head = vec![game as i32, seat, i as i32 + 1, legal.len() as i32, r.block.is_none() as i32];
                head.extend(legal.iter().map(|l| l.action.to_index()));
                head.iter().for_each(|x| out.write_all(&x.to_le_bytes()).unwrap());
                decisions += 1;
                if let Some(block) = r.block {
                    let record = service.record();
                    out.write_all(&(record.len() as i32).to_le_bytes()).unwrap();
                    record.iter().for_each(|x| out.write_all(&x.to_le_bytes()).unwrap());
                    out.write_all(&(block.len() as i32).to_le_bytes()).unwrap();
                    out.write_all(&block).unwrap();
                }
            }
        }
    }
    println!("{decisions} decisions, {errors} errors");
}
