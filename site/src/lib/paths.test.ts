import { joinBase, pagePath } from "./paths";

describe("joinBase", () => {
  it("leaves paths alone when the site is at the root", () => {
    expect(joinBase("/", "/settings/")).toBe("/settings/");
    expect(joinBase("/", "/")).toBe("/");
    expect(joinBase("", "/modules/a/b/")).toBe("/modules/a/b/");
  });

  it("puts a sub-path in front, with or without a trailing slash on it", () => {
    expect(joinBase("/KnowledgeDistillation/", "/settings/")).toBe("/KnowledgeDistillation/settings/");
    expect(joinBase("/KnowledgeDistillation", "/settings/")).toBe("/KnowledgeDistillation/settings/");
    expect(joinBase("/KnowledgeDistillation/", "/")).toBe("/KnowledgeDistillation/");
    expect(joinBase("/a/b/", "modules/x/")).toBe("/a/b/modules/x/");
  });
});

describe("pagePath", () => {
  it("uses the base the site was built with", () => {
    expect(pagePath("/instructor/")).toBe("/instructor/"); // tests build at the root
  });
});
