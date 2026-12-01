// Package service is what the shop does with its users.
package service

import (
	"fmt"

	"example.com/shop/internal/model"
	"example.com/shop/internal/store"
)

// Service promotes users.
type Service struct {
	repo store.Repo
}

// New makes a Service over a repo.
func New(repo store.Repo) *Service {
	return &Service{repo: repo}
}

// Promote makes the user an administrator.
func (s *Service) Promote(id string) (*model.User, error) {
	u, err := s.repo.Find(id)
	if err != nil {
		return nil, fmt.Errorf("promote %s: %w", id, err)
	}
	u.Role = model.Admin
	if err := s.repo.Save(u); err != nil {
		return nil, err
	}
	return u, nil
}
