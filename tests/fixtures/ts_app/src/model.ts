export type UserId = string;

export enum Role { Admin = "admin", Member = "member" }

/** A user of the shop. */
export interface User {
  id: UserId;
  role: Role;
}
