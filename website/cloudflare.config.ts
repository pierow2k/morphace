import { bindings, defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "morphace",
		compatibilityDate: "2026-06-04",
		compatibilityFlags: [
			"global_fetch_strictly_public",
			"nodejs_compat",
		],
		entrypoint: "@astrojs/cloudflare/entrypoints/server",
		observability: {
			enabled: true,
		},
		env: {
			ASSETS: bindings.assets(),
		},
	},
});
