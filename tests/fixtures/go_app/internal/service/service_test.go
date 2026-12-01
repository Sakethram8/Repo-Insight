package service

import (
	"testing"

	"example.com/shop/internal/model"
	"example.com/shop/internal/store"
)

func TestPromote(t *testing.T) {
	repo := store.NewMemRepo()
	_ = repo.Save(&model.User{ID: "u1", Role: model.Member})
	u, err := New(repo).Promote("u1")
	if err != nil || !u.IsAdmin() {
		t.Fatalf("got %v, %v", u, err)
	}
}

func TestPromoteMissing(t *testing.T) {
	if _, err := New(store.NewMemRepo()).Promote("nobody"); err == nil {
		t.Fatal("want an error")
	}
}
