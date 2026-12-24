/** The facts about every mini game, checked against the schema. For .astro files; runs at build time. */
import { gameMetaSchema, type GameMeta } from '../../lib/schemas';

const files = import.meta.glob<unknown>('/src/games/*/meta.json', { eager: true, import: 'default' });

/** All games, in the order of their lessons. */
export const games: readonly GameMeta[] = Object.entries(files)
  .map(([path, data]) => {
    const folder = path.split('/').at(-2);
    const checked = gameMetaSchema.safeParse(data);
    if (!checked.success) throw new Error(`${path}: ${checked.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`).join('; ')}`);
    if (checked.data.slug !== folder) throw new Error(`${path} says slug: ${checked.data.slug}. The slug must match the folder name.`);
    return checked.data;
  })
  .sort((a, b) => a.lesson.localeCompare(b.lesson) || a.slug.localeCompare(b.slug));

export function gameBySlug(slug: string, page: string): GameMeta {
  const meta = games.find((game) => game.slug === slug);
  if (!meta) throw new Error(`<Game slug="${slug}"> on ${page}: there is no src/games/${slug}/meta.json. Known games: ${games.map((game) => game.slug).join(', ') || 'none'}.`);
  return meta;
}
