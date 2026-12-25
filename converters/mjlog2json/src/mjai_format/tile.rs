//! A tile as mjai writes it: `1m`..`9s`, `E S W N P F C`, the red fives `5mr 5pr 5sr`, and `?` for a tile not shown.

use crate::tenhou_format::model as th;
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// The tile's tenhou.net/6 number (11-19 m, 21-29 p, 31-39 s, 41-47 honors, 51-53 red fives); 0 for a hidden tile.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile(u8);

#[derive(Debug, Error, PartialEq, Eq)]
#[error("not an mjai tile: {0:?}")]
pub struct UnknownTileName(String);

const SUITS: &str = "mps";
const HONORS: &str = "ESWNPFC";

impl Tile {
    pub const HIDDEN: Tile = Tile(0);
    pub const EAST: Tile = Tile(41);
    pub const SOUTH: Tile = Tile(42);
    pub const WEST: Tile = Tile(43);
    pub const NORTH: Tile = Tile(44);

    pub const fn is_red(self) -> bool {
        self.0 / 10 == 5
    }

    /// The same tile with a red five counted as a plain one.
    pub const fn to_black(self) -> Tile {
        if self.is_red() {
            Tile(self.0 % 10 * 10 + 5)
        } else {
            self
        }
    }

    /// `None` for a hidden tile.
    pub fn to_tenhou(self) -> Option<th::Tile> {
        th::Tile::from_u8(self.0).ok()
    }
}

impl From<th::Tile> for Tile {
    fn from(tile: th::Tile) -> Self {
        Tile(tile.to_u8())
    }
}

impl fmt::Display for Tile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let letter = |names: &str, i: u8| names.as_bytes()[usize::from(i) - 1] as char;
        match (self.0 / 10, self.0 % 10) {
            (0, _) => f.write_str("?"),
            (4, honor) => write!(f, "{}", letter(HONORS, honor)),
            (5, suit) => write!(f, "5{}r", letter(SUITS, suit)),
            (suit, rank) => write!(f, "{rank}{}", letter(SUITS, suit)),
        }
    }
}

impl fmt::Debug for Tile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl FromStr for Tile {
    type Err = UnknownTileName;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let place = |names: &str, c: u8| names.bytes().position(|x| x == c).map(|i| i as u8 + 1);
        let code = match *name.as_bytes() {
            [b'?'] => Some(0),
            [honor] => place(HONORS, honor).map(|i| 40 + i),
            [rank @ b'1'..=b'9', suit] => place(SUITS, suit).map(|i| 10 * i + (rank - b'0')),
            [b'5', suit, b'r'] => place(SUITS, suit).map(|i| 50 + i),
            _ => None,
        };
        code.map(Tile).ok_or_else(|| UnknownTileName(name.to_string()))
    }
}

impl Serialize for Tile {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Tile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Name;
        impl de::Visitor<'_> for Name {
            type Value = Tile;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an mjai tile name")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Tile, E> {
                name.parse().map_err(E::custom)
            }
        }
        deserializer.deserialize_str(Name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_tenhou_numbers() {
        for (number, name) in [(11, "1m"), (19, "9m"), (25, "5p"), (39, "9s"), (41, "E"), (44, "N"), (45, "P"), (46, "F"),
                               (47, "C"), (51, "5mr"), (52, "5pr"), (53, "5sr")] {
            let tile = Tile::from(th::Tile::from_u8(number).ok().unwrap());
            assert_eq!(tile.to_string(), name);
        }
        let all: Vec<Tile> = (0..=u8::MAX).filter_map(|x| th::Tile::from_u8(x).ok()).map(Tile::from).collect();
        assert_eq!(all.len(), 37);
        for tile in all {
            assert_eq!(tile.to_string().parse(), Ok(tile));
            assert_eq!(Tile::from(tile.to_tenhou().unwrap()), tile);
        }
        assert_eq!("?".parse(), Ok(Tile::HIDDEN));
        assert!(Tile::HIDDEN.to_tenhou().is_none());
    }

    #[test]
    fn red_fives() {
        let tile = |name: &str| name.parse::<Tile>().unwrap();
        for (red, black) in [("5mr", "5m"), ("5pr", "5p"), ("5sr", "5s")] {
            assert!(tile(red).is_red() && !tile(black).is_red());
            assert_eq!(tile(red).to_black(), tile(black));
        }
        assert_eq!(tile("C").to_black(), tile("C"));
        assert_eq!(Tile::HIDDEN.to_black(), Tile::HIDDEN);
    }

    #[test]
    fn json_and_bad_names() {
        let tiles: Vec<Tile> = serde_json::from_str(r#"["5sr","?","P"]"#).unwrap();
        assert_eq!(serde_json::to_string(&tiles).unwrap(), r#"["5sr","?","P"]"#);
        for bad in ["", "0m", "10m", "1z", "4mr", "5mr ", "e", "X", "\u{4e2d}"] {
            assert!(bad.parse::<Tile>().is_err(), "{bad}");
        }
        assert!(serde_json::from_str::<Tile>("5").is_err());
    }
}
