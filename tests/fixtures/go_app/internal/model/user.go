// Package model holds the shop's records.
package model

// Role is what a user may do.
type Role string

const (
	Member Role = "member"
	Admin  Role = "admin"
)

// User is a shop account.
type User struct {
	ID   string
	Role Role
}

// IsAdmin says whether the user is an administrator.
func (u User) IsAdmin() bool { return u.Role == Admin }
