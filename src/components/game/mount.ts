/** Connects every game on the page to its code in src/games/<slug>/. */
import { startHarness, type GameModule } from '../../lib/game';

const views = import.meta.glob<GameModule>('/src/games/*/view.ts');
// As text, because Astro links every style sheet that a script can import to every page with that script.
const styles = import.meta.glob<string>('/src/games/*/style.css', { query: '?inline', import: 'default' });

function addStyle(slug: string, css: string): void {
  if (document.head.querySelector(`style[data-game-style="${slug}"]`)) return;
  const style = document.createElement('style');
  style.dataset.gameStyle = slug;
  style.textContent = css;
  document.head.append(style);
}

for (const host of document.querySelectorAll<HTMLElement>('[data-game]')) {
  const slug = host.dataset.game!;
  const folder = `/src/games/${slug}`;
  startHarness(host, async () => {
    const view = views[`${folder}/view.ts`];
    if (!view) throw new Error(`${folder}/view.ts does not exist.`);
    const [game, css] = await Promise.all([view(), styles[`${folder}/style.css`]?.()]);
    if (css) addStyle(slug, css);
    return game;
  });
}
