// Keep the existing entry point and use the current Asset Studio browser checks.
process.env.ASSET_STUDIO_QA_URL ??= 'http://127.0.0.1:8000';
process.env.ASSET_STUDIO_QA_CDP ??= 'http://127.0.0.1:9337';
await import('./asset_studio_smoke.mjs');
