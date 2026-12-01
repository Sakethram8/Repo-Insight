// Command shop promotes one user.
package main

import (
	"fmt"
	"os"

	"example.com/shop/internal/model"
	"example.com/shop/internal/service"
	"example.com/shop/internal/store"
)

func main() {
	repo := store.NewMemRepo()
	_ = repo.Save(&model.User{ID: os.Args[1], Role: model.Member})
	u, err := service.New(repo).Promote(os.Args[1])
	fmt.Println(u, err)
}
