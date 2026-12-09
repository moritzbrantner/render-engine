// `bun test`'s preload (bunfig.toml): builds three-lighting into dist/ before any test loads it.
import { buildThreeLighting } from './build.mjs';

buildThreeLighting();
