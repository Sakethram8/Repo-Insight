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

test("promotes a large batch", () => {
  // Long enough for a sampling profiler (repo-insight observe) to see each call.
  const repo = createService();
  for (let i = 0; i < 200_000; i++) {
    repo.save({ id: `u${i}`, role: Role.Member });
    promote(repo, `u${i}`);
  }
  assert.equal(repo.find("u199999")?.role, Role.Admin);
});
