/** The prerequisite graph of the course: what to draw, and what a lesson needs and opens up. Pure, no DOM. */

export interface Node { id: string; needs: readonly string[] }
export interface Edge { from: string; to: string }

/** Everything that has to come before a lesson, directly or through another lesson. */
export function ancestors(nodes: readonly Node[], id: string): Set<string> {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const found = new Set<string>();
  const visit = (at: string, trail: readonly string[]) => {
    if (trail.includes(at)) throw new Error(`The prerequisites go in a circle: ${[...trail, at].join(' needs ')}.`);
    const node = byId.get(at);
    if (!node) throw new Error(`"${trail.at(-1)}" needs "${at}", which is not a lesson.`);
    for (const need of node.needs) {
      visit(need, [...trail, at]);
      found.add(need);
    }
  };
  visit(id, []);
  return found;
}

/**
 * The lines to draw. When lesson 5 needs 3 and 4, and 4 already needs 3, a line from 3 to 5 says nothing
 * new, so it is left out. What remains is the smallest set of lines with the same meaning.
 */
export function essentialEdges(nodes: readonly Node[]): Edge[] {
  const before = new Map(nodes.map((node) => [node.id, ancestors(nodes, node.id)]));
  return nodes.flatMap((node) => node.needs
    .filter((need) => !node.needs.some((other) => other !== need && before.get(other)!.has(need)))
    .map((from) => ({ from, to: node.id })));
}

/** Lessons whose direct prerequisites include this one. */
export const opensUp = (nodes: readonly Node[], id: string): string[] => nodes.filter((node) => node.needs.includes(id)).map((node) => node.id);

/** The first lesson after which there is a choice, and what the choice is. Null when the trail never forks. */
export function firstFork(nodes: readonly Node[]): { at: string; to: string[] } | null {
  const edges = essentialEdges(nodes);
  for (const { id } of nodes) {
    const to = edges.filter((edge) => edge.from === id).map((edge) => edge.to);
    if (to.length > 1) return { at: id, to };
  }
  return null;
}

/** [0, 1, 2, 5] becomes "0 to 2 and 5". */
export function ranges(numbers: readonly number[]): string {
  const runs: [number, number][] = [];
  for (const number of [...numbers].sort((a, b) => a - b)) {
    const run = runs.at(-1);
    if (run && run[1] === number - 1) run[1] = number;
    else runs.push([number, number]);
  }
  return new Intl.ListFormat('en-GB').format(runs.flatMap(([a, b]) => (b - a > 1 ? [`${a} to ${b}`] : b > a ? [String(a), String(b)] : [String(a)])));
}
