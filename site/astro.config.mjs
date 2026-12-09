import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import react from "@astrojs/react";

// The site is normally served from the root of a domain. The GitHub Pages preview sets
// SITE_BASE to its sub-path, such as "/KnowledgeDistillation".
const base = process.env.SITE_BASE || "/";

export default defineConfig({
  base,
  integrations: [mdx(), react()],
  trailingSlash: "always",
  build: { format: "directory" },
  markdown: {
    // High-contrast themes keep code comments readable in both site themes.
    shikiConfig: {
      themes: { light: "github-light-high-contrast", dark: "github-dark-high-contrast" },
    },
  },
});
