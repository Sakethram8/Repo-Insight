package store

import "example.com/shop/internal/model"

// lookup is the map read behind Find, kept in its own file.
func (r *MemRepo) lookup(id string) *model.User {
	return r.users[id]
}

// AuditRepo is a MemRepo that counts writes.
type AuditRepo struct {
	*MemRepo
	Writes int
}

// Save counts the write, then saves.
func (a *AuditRepo) Save(u *model.User) error {
	a.Writes++
	return a.MemRepo.Save(u)
}
