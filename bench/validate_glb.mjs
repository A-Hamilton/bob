// Runs the Khronos glTF validator on GLB files:
//   npm install gltf-validator && node bench/validate_glb.mjs scene.glb
import { readFileSync } from 'fs';
import { createRequire } from 'module';
const require = createRequire(process.cwd() + '/');
const validator = require('gltf-validator');
let failed = 0;
for (const f of process.argv.slice(2)) {
  const r = await validator.validateBytes(new Uint8Array(readFileSync(f)));
  const i = r.issues;
  console.log(`${f}: errors=${i.numErrors} warnings=${i.numWarnings} infos=${i.numInfos} hints=${i.numHints}`);
  for (const m of i.messages) console.log(`  [${['error', 'warning', 'info', 'hint'][m.severity]}] ${m.code} ${m.pointer || ''}: ${m.message}`);
  if (i.numErrors > 0) failed = 1;
}
process.exit(failed);
