package store

import (
	"errors"

	"example.com/shop/internal/model"
)

// ErrMissing means no user has the id.
var ErrMissing = errors.New("store: no such user")

// MemRepo keeps users in memory.
type MemRepo struct {
	users map[string]*model.User
	log   Logger
}

// NewMemRepo makes an empty MemRepo.
func NewMemRepo() *MemRepo {
	return &MemRepo{users: map[string]*model.User{}}
}

// Find returns the user with the id.
func (r *MemRepo) Find(id string) (*model.User, error) {
	u := r.lookup(id)
	if u == nil {
		r.log.Printf("missing %s", id)
		return nil, ErrMissing
	}
	return u, nil
}

// Save stores the user.
func (r *MemRepo) Save(u *model.User) error {
	r.users[u.ID] = u
	return nil
}
