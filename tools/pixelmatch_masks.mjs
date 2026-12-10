import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const [tasksPath, output, packages] = process.argv.slice(2);
const require = createRequire(path.join(path.resolve(packages), 'package.json'));
const { PNG } = require('pngjs');
const entry = require.resolve('pixelmatch');
const metadata = JSON.parse(fs.readFileSync(path.join(path.dirname(entry), 'package.json'), 'utf8'));
if (metadata.version !== '7.2.0') throw new Error('Pixelmatch must be version 7.2.0');
const { default: pixelmatch } = await import(pathToFileURL(entry).href);
const tasks = JSON.parse(fs.readFileSync(tasksPath, 'utf8'));
fs.mkdirSync(output, { recursive: true });
for (const [id, before, after] of tasks) {
    if (!/^\d{3,4}$/.test(id)) throw new Error('Invalid pair ID');
    const a = PNG.sync.read(fs.readFileSync(before));
    const b = PNG.sync.read(fs.readFileSync(after));
    if (a.width !== b.width || a.height !== b.height) {
        throw new Error('Different screenshot dimensions for pair ' + id);
    }
    const mask = new PNG({ width: a.width, height: a.height });
    pixelmatch(a.data, b.data, mask.data, a.width, a.height, {
        threshold: 0.20, includeAA: false, diffMask: true,
    });
    fs.writeFileSync(path.join(output, id + '.png'), PNG.sync.write(mask));
}
