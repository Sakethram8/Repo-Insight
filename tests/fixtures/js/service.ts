import { Database } from './db';
import config from './config';
const { logger } = require('./log');

/** Loads a user and its roles from the database. */
export class UserService {
  constructor(db: Database) {
    this.db = db;
  }

  async findUser(id: string): Promise<User> {
    const row = await this.db.query(id);
    if (!row) {
      throw new NotFoundError(id);
    }
    config.lastLookup = id;
    return hydrate(row, logger.level);
  }
}

export const hydrate = (row, level) => normalize(row);
