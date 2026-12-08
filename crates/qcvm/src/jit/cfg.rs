//! Splits QuakeC functions into basic blocks.

use crate::{ops::Opcode, progs::functions::Statement};

/// Where control goes after a statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    /// The statement at this index in the function.
    Stmt(usize),
    /// Outside the function. The interpreter fails with "Out-of-bounds instruction access" when it
    /// gets there, without the context of the statement that jumped.
    OutOfBounds,
    /// A jump with an offset of 0, which fails at the jump ("Tried to jump with an offset of 0").
    ZeroOffset,
}

impl Target {
    /// Where a jump by `offset` from statement `pc` goes, in a function of `len` statements.
    pub(crate) fn jump(pc: usize, offset: i16, len: usize) -> Self {
        if offset == 0 {
            return Self::ZeroOffset;
        }

        match pc.checked_add_signed(offset.into()) {
            Some(target) if target < len => Self::Stmt(target),
            _ => Self::OutOfBounds,
        }
    }

    /// The statement after `pc`, in a function of `len` statements.
    pub(crate) fn next(pc: usize, len: usize) -> Self {
        if pc + 1 < len {
            Self::Stmt(pc + 1)
        } else {
            Self::OutOfBounds
        }
    }
}

/// How a statement passes control on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    /// To the next statement.
    Next(Target),
    /// Unconditionally (`GOTO`).
    Goto(Target),
    /// To `taken` if the condition holds (it is nonzero for `IF`, zero for `IFNOT`), otherwise to
    /// `not_taken`. The condition is always evaluated first.
    Branch { taken: Target, not_taken: Target },
    /// Out of the function (`RETURN` or `DONE`).
    Return,
}

impl Exit {
    /// How statement `pc` of a function of `len` statements passes control on.
    pub(crate) fn of(statement: &Statement, pc: usize, len: usize) -> Self {
        match statement.opcode {
            Opcode::Done | Opcode::Return => Self::Return,
            Opcode::Goto => Self::Goto(Target::jump(pc, statement.arg1, len)),
            Opcode::If | Opcode::IfNot => Self::Branch {
                taken: Target::jump(pc, statement.arg2, len),
                not_taken: Target::next(pc, len),
            },
            _ => Self::Next(Target::next(pc, len)),
        }
    }

    /// The statements that control may go to.
    pub(crate) fn successors(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            Self::Next(target) | Self::Goto(target) => (Some(target), None),
            Self::Branch { taken, not_taken } => (Some(taken), Some(not_taken)),
            Self::Return => (None, None),
        };

        [a, b]
            .into_iter()
            .flatten()
            .filter_map(|target| match target {
                Target::Stmt(index) => Some(index),
                Target::OutOfBounds | Target::ZeroOffset => None,
            })
    }

    /// Whether this ends a basic block.
    fn is_terminator(self) -> bool {
        !matches!(self, Self::Next(_))
    }
}

/// A function's basic blocks. Each block is a range of statements that only control flow enters
/// at the start of, and that only the last statement of leaves (other than by an error).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cfg {
    /// The first statement of each block, in order. Each block ends where the next one starts (or
    /// at the end of the function). Empty for a function without statements.
    starts: Vec<usize>,
    len: usize,
}

impl Cfg {
    /// Splits the statements of a function into blocks.
    pub(crate) fn new(statements: &[Statement]) -> Self {
        let len = statements.len();
        let mut is_start = vec![false; len];

        if let Some(entry) = is_start.first_mut() {
            *entry = true;
        }

        for (pc, statement) in statements.iter().enumerate() {
            let exit = Exit::of(statement, pc, len);
            if !exit.is_terminator() {
                continue;
            }
            for target in exit.successors() {
                is_start[target] = true;
            }
            if let Target::Stmt(next) = Target::next(pc, len) {
                is_start[next] = true;
            }
        }

        let starts = is_start
            .iter()
            .enumerate()
            .filter_map(|(pc, start)| start.then_some(pc))
            .collect();

        Self { starts, len }
    }

    /// The blocks, as ranges of statement indices.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let ends = self.starts.iter().skip(1).copied().chain([self.len]);
        self.starts.iter().zip(ends).map(|(&start, end)| start..end)
    }

    /// The index of the block starting at statement `pc`, if one does.
    pub(crate) fn block_at(&self, pc: usize) -> Option<usize> {
        self.starts.binary_search(&pc).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stmt(opcode: Opcode, arg1: i16, arg2: i16) -> Statement {
        Statement {
            opcode,
            arg1,
            arg2,
            arg3: 0,
        }
    }

    #[test]
    fn targets() {
        assert_eq!(Target::jump(2, -2, 5), Target::Stmt(0));
        assert_eq!(Target::jump(2, -3, 5), Target::OutOfBounds);
        assert_eq!(Target::jump(2, 2, 5), Target::Stmt(4));
        assert_eq!(Target::jump(2, 3, 5), Target::OutOfBounds);
        assert_eq!(Target::jump(2, 0, 5), Target::ZeroOffset);
        assert_eq!(Target::next(3, 5), Target::Stmt(4));
        assert_eq!(Target::next(4, 5), Target::OutOfBounds);
    }

    /// A loop with a conditional exit, and dead code after a return.
    #[test]
    fn blocks() {
        let statements = [
            /* 0 */ stmt(Opcode::AddF, 10, 11),
            /* 1 */ stmt(Opcode::IfNot, 10, 3),
            /* 2 */ stmt(Opcode::Goto, -2, 0),
            /* 3 */ stmt(Opcode::MulF, 10, 11),
            /* 4 */ stmt(Opcode::Return, 10, 0),
            /* 5 */ stmt(Opcode::AddF, 10, 11),
            /* 6 */ stmt(Opcode::If, 10, 0),
        ];
        let cfg = Cfg::new(&statements);

        assert_eq!(
            cfg.blocks().collect::<Vec<_>>(),
            [0..2, 2..3, 3..4, 4..5, 5..7]
        );
        assert_eq!(cfg.block_at(4), Some(3));
        assert_eq!(cfg.block_at(6), None);

        // An `IF` with offset 0 only fails when it is taken, and its fallthrough leaves the
        // function.
        assert_eq!(
            Exit::of(&statements[6], 6, statements.len()),
            Exit::Branch {
                taken: Target::ZeroOffset,
                not_taken: Target::OutOfBounds
            }
        );
    }

    #[test]
    fn empty() {
        let cfg = Cfg::new(&[]);
        assert_eq!(cfg.blocks().count(), 0);
    }
}
