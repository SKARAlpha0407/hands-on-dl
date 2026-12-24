/**
 * Light and shadow for the map on the home page, as two small PNGs. The light comes from the
 * upper left, the custom on paper maps. Runs at build time.
 */
import { deflateSync } from 'node:zlib';
import { gradient, HEIGHT, WIDTH } from './terrain';

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (const byte of bytes) c = crcTable[(c ^ byte) & 0xff]! ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(name: string, data: Uint8Array): Buffer {
  const body = Buffer.concat([Buffer.from(name, 'latin1'), data]);
  const out = Buffer.alloc(body.length + 8);
  out.writeUInt32BE(data.length, 0);
  body.copy(out, 4);
  out.writeUInt32BE(crc(body), body.length + 4);
  return out;
}

/**
 * Greyscale pictures for two SVG masks: one is bright where a slope faces away from the light, the other
 * where it faces the light. The page fills them with its own colours, so both themes get their own relief.
 */
export function hillshade(side: 'shadow' | 'light', columns = 200, rows = 144): string {
  const sun = { x: -0.5, y: -0.5, z: Math.SQRT1_2 };
  const raw = Buffer.alloc(rows * (1 + columns));
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const slope = gradient({ x: ((c + 0.5) * WIDTH) / columns, y: ((r + 0.5) * HEIGHT) / rows });
      const length = Math.hypot(slope.x, slope.y, 1);
      const bright = (-slope.x * sun.x - slope.y * sun.y + sun.z) / length - sun.z;
      const amount = side === 'shadow' ? -bright * 1.05 : bright * 3.2;
      raw[r * (1 + columns) + 1 + c] = Math.round(Math.min(1, Math.max(0, amount)) * 64) * 3.98; // few levels, so the file stays small
    }
  }
  const head = Buffer.alloc(13);
  head.writeUInt32BE(columns, 0);
  head.writeUInt32BE(rows, 4);
  head.set([8, 0, 0, 0, 0], 8); // 8 bits, grey
  const png = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', head), chunk('IDAT', deflateSync(raw, { level: 9 })), chunk('IEND', new Uint8Array()),
  ]);
  return `data:image/png;base64,${png.toString('base64')}`;
}
