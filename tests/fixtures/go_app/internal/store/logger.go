package store

import "fmt"

// Logger writes notes, or nothing when quiet.
type Logger struct{ Quiet bool }

// Printf writes one note.
func (l Logger) Printf(format string, args ...any) {
	if !l.Quiet {
		fmt.Printf(format+"\n", args...)
	}
}
