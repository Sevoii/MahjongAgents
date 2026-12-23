//! The batch's arrays: name, element type and shape, laid out one after the other in one buffer.

/// A dimension: the batch's decisions (M), game rows (U), new events (E), discards after a call (T), or a fixed size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    M,
    U,
    E,
    T,
    N(usize),
}

/// The sizes of a batch's own dimensions, or a buffer's room for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub m: usize,
    pub u: usize,
    pub e: usize,
    pub t: usize,
}

impl Sizes {
    fn of(&self, d: Dim) -> usize {
        match d {
            Dim::M => self.m,
            Dim::U => self.u,
            Dim::E => self.e,
            Dim::T => self.t,
            Dim::N(n) => n,
        }
    }

    /// Both together.
    pub fn plus(&self, o: &Sizes) -> Sizes {
        Sizes {
            m: self.m + o.m,
            u: self.u + o.u,
            e: self.e + o.e,
            t: self.t + o.t,
        }
    }

    /// Whether it has room for `o`.
    pub fn holds(&self, o: &Sizes) -> bool {
        o.m <= self.m && o.u <= self.u && o.e <= self.e && o.t <= self.t
    }
}

/// An element type of the arrays.
pub trait Elem: Copy {
    const NAME: &'static str;
}

impl Elem for u8 {
    const NAME: &'static str = "u1";
}
impl Elem for i8 {
    const NAME: &'static str = "i1";
}
impl Elem for i16 {
    const NAME: &'static str = "i2";
}
impl Elem for i32 {
    const NAME: &'static str = "i4";
}
impl Elem for f32 {
    const NAME: &'static str = "f4";
}

/// One array of the table.
pub struct Spec {
    pub name: &'static str,
    pub ty: &'static str,
    size: usize,
    pub dims: &'static [Dim],
}

/// An array's index in the table with its element type.
pub struct Arr<T>(usize, std::marker::PhantomData<T>);

impl<T> Clone for Arr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Arr<T> {}

macro_rules! arrays {
    ($($id:ident $name:literal $ty:ty [$($d:expr),*];)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        enum Idx { $($id,)* }
        $(pub const $id: Arr<$ty> = Arr(Idx::$id as usize, std::marker::PhantomData);)*
        pub const ARRAYS: &[Spec] = &[$(Spec {
            name: $name,
            ty: <$ty as Elem>::NAME,
            size: std::mem::size_of::<$ty>(),
            dims: { use Dim::*; &[$($d),*] },
        },)*];
    };
}

// The meanings are in engine.py's table.
arrays! {
    ROWS "rows" f32 [M, N(37), N(21)];
    DP_ROWS "dp_rows" f32 [M, N(37), N(56)];
    OWN_STATIC "own_static" f32 [M, N(34), N(19)];
    REACT "react" f32 [M, N(10), N(5)];
    REACT_HV "react_hv" f32 [M, N(10), N(6)];
    GLOB_PRE "glob_pre" f32 [M, N(35)];
    SEAT5 "seat5" f32 [M, N(3), N(5)];
    DP_HAND "dp_hand" f32 [M, N(4)];
    T_ROWS "t_rows" f32 [T, N(21)];
    RB "rb" i32 [M];
    T_DEC "t_dec" i32 [T];
    CTX "ctx" i32 [U, N(10)];
    C_SLOTS "c_slots" i32 [U];
    C_FRESH "c_fresh" i32 [U];
    E_ROW "e_row" i32 [E];
    E_POS "e_pos" i32 [E];
    GAME "game" i32 [M];
    RT "rt" i16 [M];
    LINES "n_lines" i16 [M];
    E_TSTEP "e_tstep" i16 [E];
    C_LEN "c_len" i16 [U];
    N_TAKE_STEP "n_take_step" i16 [U, N(96)];
    N_CREATE "n_create" i16 [U, N(96)];
    HAND_REL "hand_rel" i8 [M, N(34), N(34), N(4)];
    DRAWN "drawn" i8 [M];
    E_WIN "e_win" i8 [E, N(9)];
    E_RAT_B "e_rat_b" i8 [E, N(4)];
    N_KC "n_kc" i8 [U, N(96)];
    N_TAKER "n_taker" i8 [U, N(96)];
    EFF_AFTER "eff_after" u8 [M, N(37), N(34)];
    REACT_EFF "react_eff" u8 [M, N(10), N(34)];
    LEGAL "legal" u8 [M, N(121)];
    OWN "own" u8 [M, N(34)];
    VIS "vis" u8 [M, N(34)];
    MELDS "melds" u8 [M, N(3)];
    RO "ro" u8 [M];
    LIVE "live" u8 [M];
    DKIND "dkind" u8 [M];
    T_EFF "t_eff" u8 [T, N(34)];
    T_ROW "t_row" u8 [T];
    T_SLOT "t_slot" u8 [T];
    E_N_B "e_n_b" u8 [E];
    E_ND_A "e_nd_a" u8 [E];
    E_DECL_A "e_decl_a" u8 [E];
    E_RIICHI_A "e_riichi_a" u8 [E];
    E_CALLED_A "e_called_a" u8 [E];
    E_AFTER_A "e_after_a" u8 [E];
    E_DORA_K "e_dora_k" u8 [E];
    E_RIICHI_B "e_riichi_b" u8 [E, N(4)];
    E_WRITE "e_write" u8 [E];
    N_CI "n_ci" u8 [U, N(96), N(10)];
    N_N "n_n" u8 [U];
    N_RIICHI "n_riichi" u8 [U, N(4)];
    N_MELD_K "n_meld_k" u8 [U, N(4), N(34)];
    N_MELD_T "n_meld_t" u8 [U, N(4), N(6)];
    N_MELD_F "n_meld_f" u8 [U, N(4), N(5)];
    N_DORA "n_dora" u8 [U, N(34)];
}

/// Every array starts at a multiple of this many bytes.
const ALIGN: usize = 64;

/// Where the arrays lie in a buffer with room for `sizes`.
#[derive(Clone, Debug)]
pub struct Layout {
    pub sizes: Sizes,
    offsets: Vec<usize>,
    /// The buffer's bytes.
    pub bytes: usize,
}

impl Layout {
    pub fn new(sizes: Sizes) -> Self {
        let mut at = 0;
        let offsets = ARRAYS
            .iter()
            .map(|s| {
                let o = at;
                let n: usize = s.dims.iter().map(|&d| sizes.of(d)).product();
                at = (at + n * s.size).next_multiple_of(ALIGN);
                o
            })
            .collect();
        Layout {
            sizes,
            offsets,
            bytes: at,
        }
    }

    /// (name, element type, offset in bytes, shape, the first dimension: 0 decisions, 1 game rows, 2 events, 3
    /// discards after a call) of every array.
    pub fn table(&self) -> Vec<(&'static str, &'static str, usize, Vec<usize>, usize)> {
        let axis = |d: &Dim| [Dim::M, Dim::U, Dim::E, Dim::T].iter().position(|x| x == d);
        ARRAYS
            .iter()
            .zip(&self.offsets)
            .map(|(s, &o)| {
                (
                    s.name,
                    s.ty,
                    o,
                    s.dims.iter().map(|&d| self.sizes.of(d)).collect(),
                    axis(&s.dims[0]).expect("a batch dimension first"),
                )
            })
            .collect()
    }
}

/// The buffer being filled, from several threads: no element may be written by two of them.
#[derive(Clone, Copy)]
pub struct Out<'a> {
    base: *mut u8,
    layout: &'a Layout,
}

unsafe impl Send for Out<'_> {}
unsafe impl Sync for Out<'_> {}

impl<'a> Out<'a> {
    /// # Safety
    /// `base` points to `layout.bytes` writable bytes, aligned to 4, that nothing else reads or writes while the result
    /// is used.
    pub unsafe fn new(base: *mut u8, layout: &'a Layout) -> Self {
        Out { base, layout }
    }

    /// The elements of `a` at index i of its first dimension.
    ///
    /// # Safety
    /// No two live slices may cover the same index of an array.
    #[inline]
    pub unsafe fn at<T>(&self, a: Arr<T>, i: usize) -> &'a mut [T] {
        let s = &ARRAYS[a.0];
        let n: usize = s.dims[1..]
            .iter()
            .map(|&d| self.layout.sizes.of(d))
            .product();
        assert!(i < self.layout.sizes.of(s.dims[0]));
        unsafe {
            let p = self.base.add(self.layout.offsets[a.0]).cast::<T>();
            std::slice::from_raw_parts_mut(p.add(i * n), n)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_do_not_overlap() {
        let l = Layout::new(Sizes {
            m: 5,
            u: 3,
            e: 2,
            t: 7,
        });
        let mut end = 0;
        for (i, (s, &o)) in ARRAYS.iter().zip(&l.offsets).enumerate() {
            assert!(o >= end && o % ALIGN == 0, "{}", s.name);
            end = o + s.dims.iter().map(|&d| l.sizes.of(d)).product::<usize>() * s.size;
            assert_eq!(l.table()[i].0, s.name);
        }
        assert!(l.bytes >= end);
        let mut buf = vec![0u32; l.bytes / 4 + 1];
        let out = unsafe { Out::new(buf.as_mut_ptr().cast(), &l) };
        unsafe { out.at(E_RAT_B, 1) }.fill(7);
        assert!(unsafe { out.at(E_RAT_B, 0) }.iter().all(|&x| x == 0));
        assert_eq!(unsafe { out.at(E_RAT_B, 1) }, [7; 4]);
    }
}
