/**
 * Links to the site's own pages.
 *
 * The site is normally served from the root of a domain. The GitHub Pages preview is
 * served from a sub-path, so every link to a page goes through here.
 */

/** Join a base such as "/" or "/KnowledgeDistillation/" with a path such as "/settings/". */
export function joinBase(base: string, path: string): string {
  const prefix = base.replace(/\/+$/, "");
  return `${prefix}${path.startsWith("/") ? path : `/${path}`}`;
}

/** The address of one of the site's pages, such as `pagePath("/settings/")`. */
export function pagePath(path: string): string {
  return joinBase(import.meta.env.BASE_URL, path);
}

/**
 * True for a build with no server behind it, such as the GitHub Pages preview.
 * Such a build never asks for the API, and behaves as a site with tracking off.
 */
export const STATIC_PREVIEW = import.meta.env.PUBLIC_STATIC_PREVIEW === "true";
