import { test } from "node:test";
import assert from "node:assert/strict";
import { createService, promote } from "../src/service";
import { Role } from "../src/model";

test("promote makes a member an admin", () => {
  const repo = createService();
  repo.save({ id: "u1", role: Role.Member });
  assert.equal(promote(repo, "u1").role, Role.Admin);
});

test("promote refuses an unknown user", () => {
  assert.throws(() => promote(createService(), "nobody"));
});
