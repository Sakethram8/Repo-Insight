import type { User, UserId } from "@/model";

/** Where users are kept. */
export interface UserRepo {
  find(id: UserId): User | undefined;
  save(user: User): void;
}

export abstract class BaseRepo implements UserRepo {
  abstract find(id: UserId): User | undefined;
  abstract save(user: User): void;

  exists(id: UserId): boolean {
    return this.find(id) !== undefined;
  }
}
