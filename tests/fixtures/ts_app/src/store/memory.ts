import type { User, UserId } from "@/model";
import { BaseRepo } from "./repo";

export class MemoryRepo extends BaseRepo {
  private users = new Map<UserId, User>();

  find(id: UserId): User | undefined {
    return this.users.get(id);
  }

  save(user: User): void {
    this.users.set(user.id, user);
  }
}
