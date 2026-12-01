import { Role, type User } from "@/model";
import type { UserRepo } from "@/store/repo";
import { MemoryRepo } from "@store";

export function promote(repo: UserRepo, id: string): User {
  const user = repo.find(id);
  if (!user) {
    throw new Error(`no user ${id}`);
  }
  const promoted = { ...user, role: Role.Admin };
  repo.save(promoted);
  return promoted;
}

export function createService(): UserRepo {
  return new MemoryRepo();
}
