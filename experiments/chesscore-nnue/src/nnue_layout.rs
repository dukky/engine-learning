//! Inference layout of the embedded pairwise network.
//! Any bijection preserves the integer sums, but the profitable groupings
//! depend on which pairs activate together, so `netloop.py embed` refits the
//! order to every new net (`refit_layout`: `datagen` positions, then the
//! `head_permute` test in nnue_head.rs) and rewrites the Fit line.
//! Fit: given with net h1024 (order.json).

pub(super) const ORDER: [usize; 512] = [
    112, 37, 253, 96, 246, 70, 97, 231, 184, 229, 211, 137, 93, 255, 220, 160,
    78, 51, 243, 12, 87, 233, 4, 234, 219, 95, 201, 63, 75, 13, 9, 26,
    125, 80, 155, 64, 177, 65, 187, 205, 105, 245, 33, 52, 116, 242, 49, 123,
    161, 237, 79, 31, 135, 132, 89, 77, 46, 150, 223, 68, 200, 34, 94, 250,
    88, 131, 44, 173, 144, 130, 157, 21, 198, 126, 5, 153, 241, 59, 240, 248,
    129, 207, 174, 213, 86, 74, 54, 3, 128, 119, 218, 107, 24, 182, 110, 16,
    29, 14, 20, 17, 188, 202, 30, 76, 197, 47, 226, 217, 221, 151, 103, 178,
    35, 210, 28, 134, 83, 154, 148, 238, 186, 136, 81, 27, 194, 43, 251, 127,
    85, 214, 145, 230, 232, 104, 10, 117, 195, 2, 139, 42, 191, 100, 11, 57,
    180, 91, 236, 50, 172, 73, 252, 141, 38, 183, 92, 147, 25, 165, 72, 101,
    215, 249, 162, 111, 109, 45, 193, 114, 216, 181, 222, 32, 247, 171, 113, 168,
    115, 124, 189, 163, 209, 23, 206, 18, 175, 158, 149, 0, 62, 143, 152, 196,
    224, 203, 170, 225, 82, 60, 118, 67, 99, 53, 122, 169, 208, 235, 106, 48,
    1, 8, 7, 179, 69, 176, 58, 192, 36, 15, 164, 156, 40, 212, 98, 41,
    146, 55, 90, 159, 167, 22, 142, 121, 108, 138, 102, 61, 66, 244, 228, 6,
    71, 227, 254, 133, 190, 185, 56, 140, 120, 199, 204, 166, 239, 19, 84, 39,
    401, 333, 491, 355, 481, 325, 330, 479, 452, 415, 465, 343, 283, 277, 459, 454,
    439, 494, 338, 509, 444, 311, 305, 402, 373, 264, 296, 361, 344, 334, 480, 426,
    353, 393, 337, 382, 286, 384, 438, 267, 436, 472, 504, 435, 482, 507, 394, 310,
    372, 455, 374, 289, 456, 434, 366, 462, 365, 469, 474, 367, 357, 446, 407, 336,
    391, 314, 342, 388, 397, 350, 417, 485, 294, 478, 368, 351, 422, 473, 487, 329,
    499, 429, 292, 387, 260, 302, 323, 279, 379, 413, 259, 467, 508, 335, 269, 295,
    410, 488, 381, 299, 371, 363, 447, 369, 461, 341, 502, 284, 293, 270, 327, 403,
    359, 266, 453, 458, 414, 443, 448, 389, 275, 345, 287, 276, 409, 419, 290, 486,
    319, 511, 358, 392, 347, 449, 378, 490, 349, 497, 460, 395, 346, 411, 273, 408,
    362, 406, 463, 493, 301, 261, 263, 340, 495, 468, 306, 265, 412, 280, 390, 498,
    298, 477, 398, 268, 420, 288, 356, 315, 328, 506, 375, 510, 450, 272, 291, 496,
    405, 464, 427, 308, 304, 430, 492, 505, 441, 437, 360, 320, 445, 476, 484, 396,
    425, 281, 416, 316, 297, 501, 257, 309, 370, 262, 383, 475, 400, 256, 471, 432,
    483, 442, 285, 451, 339, 503, 470, 354, 324, 399, 385, 404, 313, 500, 457, 380,
    278, 423, 433, 352, 271, 331, 317, 424, 428, 364, 418, 321, 282, 440, 318, 326,
    489, 466, 348, 300, 307, 258, 312, 322, 421, 377, 303, 431, 332, 274, 386, 376,
];

const _: () = {
    let mut seen = [false; ORDER.len()];
    let mut i = 0;
    while i < ORDER.len() {
        assert!(!seen[ORDER[i]]);
        seen[ORDER[i]] = true;
        i += 1;
    }
};

/// `ORDER` as it is used. The columns relations add to (`crate::rel`) must be their half's first; a fit to a net
/// that has them leaves them there (`netloop.py`), another one, built with some net by EVALFILE, is sorted here.
pub(super) const SLOTS: [usize; ORDER.len()] = {
    let first = if crate::rel::EMBEDDED.is_empty() { 0 } else { crate::rel::COLS / 2 };
    let mut to = [0; ORDER.len()];
    let (mut i, mut a, mut b) = (0, 0, first);
    while i < ORDER.len() {
        if ORDER[i] < first {
            to[a] = ORDER[i];
            a += 1;
        } else {
            to[b] = ORDER[i];
            b += 1;
        }
        i += 1;
    }
    to
};

/// The new place of pair `q` of the file.
pub(super) fn slot(q: usize) -> usize {
    SLOTS.iter().position(|&x| x == q).unwrap()
}

/// Reorder both halves of each row identically. Each new group of four
/// pair products can be skipped when all four inputs are zero.
pub(super) fn reorder<T: Copy + Default>(rows: &mut [T]) {
    let mut old = [T::default(); ORDER.len()];
    for half in rows.chunks_exact_mut(ORDER.len()) {
        old.copy_from_slice(half);
        for (dst, &src) in half.iter_mut().zip(&SLOTS) {
            *dst = old[src];
        }
    }
}
