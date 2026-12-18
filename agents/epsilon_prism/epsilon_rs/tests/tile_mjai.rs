// SPDX-License-Identifier: GPL-3.0-or-later
//! Physical tile ids round-trip through riichienv-core's mjai strings (red fives 16/52/88 = 0m/0p/0s).
use epsilon_rs::tile;

#[test]
fn mjai_round_trip() {
    for id in 0..136 {
        let s = tile::physical_to_mjai(id);
        let back = tile::mjai_to_physical(&s).expect("parses");
        assert_eq!(tile::type_of(back), tile::type_of(id), "{s}");
        if matches!(id, 16 | 52 | 88) {
            assert_eq!(back, id, "red five {s}");
        }
        if !tile::is_aka(id) {
            assert!(!tile::is_aka(back), "{s}");
        }
    }
    assert!(tile::mjai_to_physical("zz").is_none());
}
