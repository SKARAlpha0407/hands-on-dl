/**
 * One map symbol for each badge, as a path on a 24-unit grid, drawn as a line like the icons in Icon.astro.
 * The key is the id of the badge in src/lib/progress.ts, and a test there finds a badge without a symbol.
 */
export const signs: Readonly<Record<string, string>> = {
  // Two boot prints
  'first-steps': 'M8.5 4c2 0 2.8 1.8 2.6 4.2L10.8 12H6.6L6 8.2C5.7 5.8 6.5 4 8.5 4ZM6.8 14.5h3.9v1.2a2 2 0 0 1-3.9 0ZM16 7c1.8 0 2.6 1.7 2.3 4l-.5 3.5h-3.7l-.5-3.5C13.3 8.7 14.2 7 16 7ZM14.3 17h3.5v1a1.75 1.75 0 0 1-3.5 0Z',
  // A walking stick on a path that climbs
  'steady-pace': 'M3 20h5v-4h5v-4h5V8h3M4.5 11.5 12 4M12 4v4M12 4H8',
  // Three ridges
  'long-hike': 'M2.5 19 8 9l3 5 4-8 6.5 13ZM15 6V3h3.5L17 4.2 18.5 5.5H15',
  // A valley with water at the bottom
  'valley-floor': 'M2.5 5 9 15h6l6.5-10M8 18.5c1.3-1 2.7-1 4 0s2.7 1 4 0M12 4v6.5M9.5 8l2.5 2.5L14.5 8',
  // A sheet with every line ticked
  'clean-sheet': 'M5.5 3.5h13v17h-13ZM8.5 8l1.2 1.2L12 7M8.5 12.5l1.2 1.2L12 11.5M8.5 17l1.2 1.2L12 16M14.5 8.5h1.5M14.5 13h1.5M14.5 17.5h1.5',
  // A climbing rope tied in a knot around a peg
  'sure-footed': 'M12 21v-9M8 21h8M12 12a4.25 4.25 0 1 0 0-8.5 4.25 4.25 0 0 0 0 8.5ZM9.7 7.8l1.7 1.7 3-3.2',
  // A star over the hills
  'star-gazer': 'm12 3 1.9 3.9 4.3.6-3.1 3 .7 4.3L12 12.8l-3.8 2 .7-4.3-3.1-3 4.3-.6ZM3 20.5c3-3 6-3 9-1s6 2 9-1',
  // Stars joined by lines
  'constellation': 'M5 7.5 10.5 5l3.5 6 5.5 1.5M14 11l-3.5 7.5M5 9a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3ZM10.5 6.5a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3ZM14 12.5a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3ZM19.5 14a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3ZM10.5 20a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3Z',
  // A pocket knife
  'tinkerer': 'M4 14.5h11.5a3 3 0 0 1 0 6H4ZM4 14.5 15 4.5c1 2.5.5 4.5-1 6l-4 4M8 17.5h.1M12 17.5h.1',
  // A tent
  'builder': 'M12 4 3 20h18ZM12 4l1.5-1.5M12 4l-1.5-1.5M12 11l-3.5 9h7Z',
  // A hut with a chimney
  'workshop': 'M3 11.5 12 4l9 7.5M5.5 9.5v11h13v-11M10 20.5V14h4v6.5M16.5 7.7V4H15',
  // A camp fire
  'three-days': 'M12 3c.5 3 4.5 4.5 4.5 9a4.5 4.5 0 0 1-9 0c0-2 1-3.2 2-4.3.2 1.3.8 2 1.5 2.3C10.8 7.5 11 5 12 3ZM4 20.5l16-3M4 17.5l16 3',
  // A signpost with several arms
  'full-week': 'M12 21V3M8.5 21h7M12 4.5h6.5l2 2-2 2H12M12 10H5.5l-2 2 2 2H12',
  // A cairn: stones that stay where you put them
  'it-stuck': 'M5.5 20.5c-2 0-2.5-4 .5-4h12c3 0 2.5 4 .5 4ZM7.5 16.5c-1.5 0-1.5-3.5.5-3.5h8c2 0 2 3.5.5 3.5M9.5 13c-1.2 0-1.2-3.2.3-3.2h4.4c1.5 0 1.5 3.2.3 3.2M12 9.8a2.3 2.3 0 1 0 0-4.6 2.3 2.3 0 0 0 0 4.6Z',
};
