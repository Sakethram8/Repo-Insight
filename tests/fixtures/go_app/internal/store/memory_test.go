package store

import (
	"testing"

	"example.com/shop/internal/model"
)

func TestFindMissing(t *testing.T) {
	r := NewMemRepo()
	r.log.Quiet = true
	if _, err := r.Find("x"); err != ErrMissing {
		t.Fatalf("want ErrMissing, got %v", err)
	}
}

func TestSaveThenFind(t *testing.T) {
	r := NewMemRepo()
	_ = r.Save(&model.User{ID: "u1", Role: model.Member})
	if u, err := r.Find("u1"); err != nil || u.ID != "u1" {
		t.Fatalf("got %v, %v", u, err)
	}
}
