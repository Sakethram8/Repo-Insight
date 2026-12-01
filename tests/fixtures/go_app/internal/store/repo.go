// Package store keeps users.
package store

import "example.com/shop/internal/model"

// Repo is where users are kept.
type Repo interface {
	Find(id string) (*model.User, error)
	Save(u *model.User) error
}
