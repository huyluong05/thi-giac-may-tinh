// Keep the existing port defaults for isolated full-stack QA.
process.env.ASSET_STUDIO_QA_URL ??= 'http://127.0.0.1:8001';
process.env.ASSET_STUDIO_QA_CDP ??= 'http://127.0.0.1:9337';
await import('./asset_studio_smoke.mjs');
