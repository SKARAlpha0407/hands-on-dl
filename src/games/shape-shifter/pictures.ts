/**
 * The photos of Shape Shifter, as small drawings in letters. Each letter is one kind of ground, as in the
 * key of a map. The red left edge is added in logic.ts, and nothing in a drawing is red.
 *
 * The outer rows and columns can be repeated without harm, so one drawing gives photos of many sizes.
 */

/** What the numbers in a strip stand for. EDGE and CORNER are added to every photo. */
export const KEY = '.#mfrwko';
export const EDGE = 8;
export const CORNER = 9;

export interface Drawing { name: string; rows: readonly number[][] }

const draw = (name: string, picture: string): Drawing => ({
  name,
  rows: picture.trim().split(/\s+/).map((row) => [...row].map((letter) => KEY.indexOf(letter))),
});

/** 9 rows of 11. The first row is empty sky and may be cut off. */
export const SCENES: readonly Drawing[] = [
  draw('The mountain hut', `
    ...........
    ........oo.
    ...r....oo.
    ..rrr......
    .rrrrr.....
    rrrrrrr..f.
    .##k##..fff
    .##k##..fff
    mmmmmmmmmmm`),
  draw('Snow on the summit', `
    ...........
    .....#.....
    ....###....
    ...##r##...
    ..##rrr#.#.
    ..rrrrrr###
    .rrrrrrrrrr
    fffrfffffff
    ffffffffmmf`),
  draw('A boat on the lake', `
    ...........
    ....k......
    ....k#.....
    ....k##....
    ....k###...
    ....k......
    wwrrrrrrrww
    wwwrrrrrwww
    wwwwwwwwwww`),
  draw('The old pine', `
    ...........
    .....f.....
    ....fff....
    ...fffff...
    ....fff....
    ...fffff...
    ..fffffff..
    .....r.....
    mmmmmmmmmmm`),
  draw('A night in the tent', `
    ...........
    .oo........
    .oo...k....
    .....rrr...
    ....rrkrr..
    ...rrkkkrr.
    ..rrrkkkrrr
    mmmmmmmmmmm
    mmmmmmmmmmm`),
  draw('Tea at the hut', `
    ...........
    ....#.#....
    ...#.#.....
    ....#.#....
    ..kkkkkk...
    ..kkkkkkkk.
    ..kkkkkk.k.
    ..kkkkkkkk.
    rrrrrrrrrrr`),
  draw('The duck pond', `
    ...........
    ..##.......
    .#k#.......
    oo##.....#.
    ..##....##.
    ..########.
    ..#######..
    wwwwwwwwwww
    wwwwwwwwwww`),
  draw('The signpost', `
    ...........
    .....k.....
    ..rrrrrrr..
    ..rrrrrrrr.
    .....k.....
    ..rrrrrr...
    .rrrrrrr...
    .....k.....
    mmmmmkmmmmm`),
];

/** 6 rows of 7, like the symbols on a map. They hold no blue, so that the blue corners stand out. */
export const SYMBOLS: readonly Drawing[] = [
  draw('tent', `
    mmmmmmm
    mmm#mmm
    mm###mm
    mm#k#mm
    m##k##m
    mmmmmmm`),
  draw('tree', `
    mmmfmmm
    mmfffmm
    mfffffm
    mmfffmm
    mmmrmmm
    mmmmmmm`),
  draw('hut', `
    mmmrmmm
    mmrrrmm
    mrrrrrm
    mm#k#mm
    mm#k#mm
    mmmmmmm`),
  draw('flag', `
    mmkommm
    mmkoomm
    mmkooom
    mmkmmmm
    mmkmmmm
    mmmmmmm`),
  draw('peak', `
    mmmmmmm
    mmm#mmm
    mm##rmm
    mm#rrmm
    mrrrrrm
    mmmmmmm`),
  draw('mushroom', `
    mmmmmmm
    mmrrrmm
    mrr#rrm
    mrrrrrm
    mmm#mmm
    mmm#mmm`),
];

/**
 * Round 4: the red, green and blue amounts of each kind of ground, from 0 to 1. These numbers are the
 * data that the player reshapes, not colours of the page, so they are the same in both themes. Only the
 * edge has a red number of 1.
 */
export const COLOURS: readonly (readonly [red: number, green: number, blue: number])[] = [
  [0.5, 0.7, 0.8], [0.8, 0.8, 0.8], [0.5, 0.7, 0.3], [0.2, 0.45, 0.25], [0.6, 0.4, 0.2], [0.1, 0.4, 0.6], [0.1, 0.1, 0.15], [0.8, 0.7, 0.2], [1, 0, 0],
];
