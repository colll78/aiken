use std::{fmt::Display, ptr::NonNull, rc::Rc, sync::Arc};

use crate::{
    ast::{Constant, NamedDeBruijn, Program, Term, Type},
    data::Data,
    protocol::{
        self, DIJKSTRA_PROTOCOL_VERSION, MAX_CONSTANT_TYPE_SIZE, MAX_CONSTR_FIELDS,
        VAN_ROSSEM_PROTOCOL_VERSION,
    },
};
use num_traits::ToPrimitive;

pub mod cost_model;
mod discharge;
mod error;
pub mod eval_result;
pub mod runtime;
pub mod value;

use cost_model::{ExBudget, StepKind};
pub use error::Error;
use pallas_primitives::conway::Language;

use self::{
    cost_model::CostModel,
    runtime::{BuiltinRuntime, BuiltinSemantics},
    value::{Env, Value},
};

enum MachineState {
    Return(Value),
    Compute(Env, TermRef),
    Done(Value),
}

/// A pending continuation. The machine keeps them on a stack, with the next
/// one to resume on top.
enum Frame {
    AwaitArg(Value),
    AwaitFunTerm(Env, Rc<Term<NamedDeBruijn>>),
    AwaitFunValue(Value),
    Force,
    /// The `constr` term being evaluated, the index of the next field to
    /// compute, and the fields computed so far.
    Constr(Env, TermRef, Vec<Value>),
    /// The `case` term whose scrutinee is being evaluated.
    Cases(Env, TermRef),
}

/// A term to evaluate. The fields of `constr` and the branches of `case`
/// are stored inline rather than behind their own `Rc`, so evaluation
/// addresses them through the `Rc` that owns them instead of cloning each
/// one into a new allocation whenever it is entered.
#[derive(Clone)]
struct TermRef {
    owner: Rc<Term<NamedDeBruijn>>,
    term: NonNull<Term<NamedDeBruijn>>,
}

impl TermRef {
    #[inline(always)]
    fn get(&self) -> &Term<NamedDeBruijn> {
        // SAFETY: `term` points into the allocation kept alive by `owner`.
        // Terms behind an `Rc` are never mutated while shared, and the
        // machine never takes `&mut` to them, so the pointee is stable.
        unsafe { self.term.as_ref() }
    }

    /// The `n`th inline child of this `constr` or `case` term.
    #[inline(always)]
    fn child(&self, n: usize) -> TermRef {
        let (Term::Constr {
            fields: children, ..
        }
        | Term::Case {
            branches: children, ..
        }) = self.get()
        else {
            unreachable!("only constr and case terms have inline children")
        };

        TermRef {
            owner: self.owner.clone(),
            term: NonNull::from(&children[n]),
        }
    }
}

impl From<Rc<Term<NamedDeBruijn>>> for TermRef {
    #[inline(always)]
    fn from(owner: Rc<Term<NamedDeBruijn>>) -> Self {
        let term = NonNull::from(owner.as_ref());

        TermRef { owner, term }
    }
}

pub const TERM_COUNT: usize = 9;
// Builtin tags are sparse; this is the highest tag plus one for debug counters.
pub const BUILTIN_COUNT: usize = 101;

/// The memory and CPU spent on each step kind, then on each builtin, in
/// that order.
pub type SpendCounter = [i64; (TERM_COUNT + BUILTIN_COUNT) * 2];

#[derive(Debug, Clone)]
pub enum Trace {
    Log(String),
    Label(String),
}

impl Display for Trace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Trace::Log(log) => f.write_str(log),
            Trace::Label(label) => f.write_str(label),
        }
    }
}

impl Trace {
    pub fn unwrap_log(self) -> Option<String> {
        match self {
            Trace::Log(log) => Some(log),
            _ => None,
        }
    }

    pub fn unwrap_label(self) -> Option<String> {
        match self {
            Trace::Label(label) => Some(label),
            _ => None,
        }
    }
}

/// A UPLC program that has already passed whole-program ledger checks
/// (language availability, closedness, builtin availability, `constr` field
/// count, and constant type tag depth) for a specific `(Language,
/// protocol_major_version)`.
///
/// Applying `Data` arguments via [`CheckedProgram::apply_data`] preserves
/// every checked invariant (`Constant::Data` has a single type tag, no
/// builtins, no `constr`, and no free variables), so a cached program can be
/// checked once and evaluated repeatedly with [`Machine::run_checked_program`]
/// or [`Machine::evaluate_checked_program`] without re-walking its AST on
/// every run.
#[derive(Debug, Clone)]
pub struct CheckedProgram {
    program: Program<NamedDeBruijn>,
    language: Language,
    protocol_major_version: u16,
}

impl CheckedProgram {
    /// Runs the ledger's whole-program checks for `(language,
    /// protocol_major_version)` once and returns a reusable `CheckedProgram`.
    pub fn new(
        program: Program<NamedDeBruijn>,
        language: Language,
        protocol_major_version: u16,
    ) -> Result<Self, Error> {
        if protocol_major_version < protocol::language_introduced_in(&language) {
            return Err(Error::LanguageNotAvailable(language));
        }

        check_term_for_protocol(&language, protocol_major_version, &program.term)?;

        Ok(Self {
            program,
            language,
            protocol_major_version,
        })
    }

    pub(crate) fn from_checked(
        program: Program<NamedDeBruijn>,
        language: Language,
        protocol_major_version: u16,
    ) -> Self {
        Self {
            program,
            language,
            protocol_major_version,
        }
    }

    pub fn version(&self) -> (usize, usize, usize) {
        self.program.version
    }

    pub fn language(&self) -> &Language {
        &self.language
    }

    pub fn protocol_major_version(&self) -> u16 {
        self.protocol_major_version
    }

    pub fn program(&self) -> &Program<NamedDeBruijn> {
        &self.program
    }

    pub fn into_program(self) -> Program<NamedDeBruijn> {
        self.program
    }

    /// Applies one `Data` argument while preserving all checked invariants.
    pub fn apply_data(&self, data: impl Into<Data>) -> Self {
        Self {
            program: self.program.apply_data(data),
            language: self.language.clone(),
            protocol_major_version: self.protocol_major_version,
        }
    }
}

pub struct Machine {
    costs: Arc<CostModel>,
    pub ex_budget: ExBudget,
    slippage: u32,
    unbudgeted_steps: [u32; 10],
    pub traces: Vec<Trace>,
    pub spend_counter: Option<SpendCounter>,
    semantics: BuiltinSemantics,
    caser: Caser,
    language: Language,
    protocol_major_version: u16,
    frames: Vec<Frame>,
}

/// What `case` may scrutinise besides `constr` values (Plutus'
/// `defaultCaserBuiltinFor`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Caser {
    /// Nothing else: before protocol version 11 (Van Rossem).
    ConstrOnly,
    /// Unit, booleans, integers, lists and pairs.
    BuiltinsButData,
    /// Data too: from protocol version 12 (Dijkstra), in UPLC 1.2.0 programs.
    Builtins,
}

impl Machine {
    /// A machine for `version` under protocol version 11 (Van Rossem).
    pub fn new(
        version: Language,
        costs: CostModel,
        initial_budget: ExBudget,
        slippage: u32,
    ) -> Machine {
        Self::build(
            version,
            VAN_ROSSEM_PROTOCOL_VERSION,
            Arc::new(costs),
            initial_budget,
            slippage,
            None,
        )
    }

    pub fn new_with_protocol(
        version: Language,
        protocol_major_version: u16,
        costs: CostModel,
        initial_budget: ExBudget,
        slippage: u32,
    ) -> Machine {
        Self::build(
            version,
            protocol_major_version,
            Arc::new(costs),
            initial_budget,
            slippage,
            None,
        )
    }

    /// Creates a machine sharing a pre-initialized [`CostModel`] across
    /// evaluations without rebuilding or copying the cost model per run.
    pub fn new_with_shared_costs(
        version: Language,
        protocol_major_version: u16,
        costs: Arc<CostModel>,
        initial_budget: ExBudget,
        slippage: u32,
    ) -> Machine {
        Self::build(
            version,
            protocol_major_version,
            costs,
            initial_budget,
            slippage,
            None,
        )
    }

    pub fn new_debug(
        version: Language,
        costs: CostModel,
        initial_budget: ExBudget,
        slippage: u32,
    ) -> Machine {
        Self::build(
            version,
            VAN_ROSSEM_PROTOCOL_VERSION,
            Arc::new(costs),
            initial_budget,
            slippage,
            Some([0; (TERM_COUNT + BUILTIN_COUNT) * 2]),
        )
    }

    pub fn new_debug_with_protocol(
        version: Language,
        protocol_major_version: u16,
        costs: CostModel,
        initial_budget: ExBudget,
        slippage: u32,
    ) -> Machine {
        Self::build(
            version,
            protocol_major_version,
            Arc::new(costs),
            initial_budget,
            slippage,
            Some([0; (TERM_COUNT + BUILTIN_COUNT) * 2]),
        )
    }

    fn build(
        language: Language,
        protocol_major_version: u16,
        costs: Arc<CostModel>,
        initial_budget: ExBudget,
        slippage: u32,
        spend_counter: Option<SpendCounter>,
    ) -> Machine {
        let semantics =
            BuiltinSemantics::for_language_and_protocol(&language, protocol_major_version);

        let caser = if protocol_major_version < VAN_ROSSEM_PROTOCOL_VERSION {
            Caser::ConstrOnly
        } else {
            Caser::BuiltinsButData
        };

        Machine {
            costs,
            ex_budget: initial_budget,
            slippage,
            unbudgeted_steps: [0; 10],
            traces: vec![],
            spend_counter,
            semantics,
            caser,
            language,
            protocol_major_version,
            frames: vec![],
        }
    }

    /// Evaluates a program. From protocol version 12 (Dijkstra), `case` may
    /// scrutinise Data in programs of UPLC version 1.2.0 or later (Plutus'
    /// `defaultCaserBuiltinFor`).
    ///
    /// The ledger only runs programs whose UPLC version the ledger language
    /// has at the protocol version (see
    /// [`protocol::is_uplc_version_available`]); this does not check that.
    ///
    /// The value the program returns is discharged into a term, which can be
    /// exponentially larger; [`Program::eval`] and the like only discharge it
    /// when asked to.
    pub fn run_program(
        &mut self,
        program: Program<NamedDeBruijn>,
    ) -> Result<Term<NamedDeBruijn>, Error> {
        self.evaluate_program(program)
            .map(|value| discharge::value_as_term(&value))
    }

    /// Evaluates a [`CheckedProgram`] without re-running whole-program AST
    /// checks when the machine's `(language, protocol_major_version)` matches
    /// the checked program's. If they differ, falls back to full validation.
    pub fn run_checked_program(
        &mut self,
        checked: CheckedProgram,
    ) -> Result<Term<NamedDeBruijn>, Error> {
        self.evaluate_checked_program(checked)
            .map(|value| discharge::value_as_term(&value))
    }

    /// Evaluates a [`CheckedProgram`] to its return [`Value`] without
    /// discharging it into a term, skipping whole-program AST checks when the
    /// machine's `(language, protocol_major_version)` matches.
    pub fn evaluate_checked_program(&mut self, checked: CheckedProgram) -> Result<Value, Error> {
        if checked.language != self.language
            || checked.protocol_major_version != self.protocol_major_version
        {
            return self.evaluate_program(checked.program);
        }

        if self.protocol_major_version >= DIJKSTRA_PROTOCOL_VERSION
            && checked.program.version >= (1, 2, 0)
        {
            self.caser = Caser::Builtins;
        }

        self.evaluate_checked_term(checked.program.term)
    }

    /// Evaluates a term, as [`Machine::run_program`] evaluates the term of a
    /// program of UPLC version 1.1.0.
    pub fn run(&mut self, term: Term<NamedDeBruijn>) -> Result<Term<NamedDeBruijn>, Error> {
        self.evaluate_term(term)
            .map(|value| discharge::value_as_term(&value))
    }

    /// Evaluates a program, as [`Machine::run_program`] does, to the value
    /// it returns.
    pub(crate) fn evaluate_program(
        &mut self,
        program: Program<NamedDeBruijn>,
    ) -> Result<Value, Error> {
        if self.protocol_major_version >= DIJKSTRA_PROTOCOL_VERSION && program.version >= (1, 2, 0)
        {
            self.caser = Caser::Builtins;
        }

        self.evaluate_term(program.term)
    }

    fn evaluate_term(&mut self, term: Term<NamedDeBruijn>) -> Result<Value, Error> {
        if self.protocol_major_version < protocol::language_introduced_in(&self.language) {
            return Err(Error::LanguageNotAvailable(self.language.clone()));
        }

        self.check_term(&term)?;

        self.evaluate_checked_term(term)
    }

    fn evaluate_checked_term(&mut self, term: Term<NamedDeBruijn>) -> Result<Value, Error> {
        let startup_budget = self.costs.machine_costs.get(StepKind::StartUp);

        self.spend_budget(startup_budget)?;

        let result = self.evaluate(term);

        // A failed evaluation leaves its pending frames on the stack; drop them
        // now instead of keeping what they hold alive with the machine.
        self.frames.clear();

        result
    }

    fn evaluate(&mut self, term: Term<NamedDeBruijn>) -> Result<Value, Error> {
        use MachineState::*;

        let mut state = Compute(Env::default(), Rc::new(term).into());

        loop {
            state = match state {
                Compute(env, t) => self.compute(env, t)?,
                Return(value) => self.return_compute(value)?,
                Done(value) => {
                    return Ok(value);
                }
            };
        }
    }

    /// Reject, before any budget is spent, terms the ledger would refuse to
    /// evaluate. The ledger refuses to decode (Plutus' `deserialiseScript`):
    ///
    /// - builtins the ledger language does not have yet at the protocol
    ///   version (see `DefaultFunction::introduced_in`);
    /// - `constr` terms with more than 1024 fields;
    /// - constants whose type takes more than 32 tags to encode.
    ///
    /// It also refuses to evaluate open terms (`mkTermToEvaluate`), although
    /// before protocol version 12 (Dijkstra) its scope check does not look
    /// inside `constr` and `case` (Plutus' `checkScope NoCaseConstr`), so a
    /// free variable there only fails the program if it is evaluated.
    ///
    /// These are whole-program rules: occurrences in latent code (under
    /// lambdas, delays or untaken branches) count too.
    fn check_term(&self, term: &Term<NamedDeBruijn>) -> Result<(), Error> {
        check_term_for_protocol(&self.language, self.protocol_major_version, term)
    }

    #[inline(always)]
    fn compute(&mut self, env: Env, term: TermRef) -> Result<MachineState, Error> {
        match term.get() {
            Term::Var(name) => {
                self.step_and_maybe_spend(StepKind::Var)?;

                let val = self.lookup_var(name.as_ref(), &env)?;

                Ok(MachineState::Return(val))
            }
            Term::Delay(body) => {
                self.step_and_maybe_spend(StepKind::Delay)?;

                Ok(MachineState::Return(Value::Delay(body.clone(), env)))
            }
            Term::Lambda {
                parameter_name,
                body,
            } => {
                self.step_and_maybe_spend(StepKind::Lambda)?;

                Ok(MachineState::Return(Value::Lambda {
                    parameter_name: parameter_name.clone(),
                    body: body.clone(),
                    env,
                }))
            }
            Term::Apply { function, argument } => {
                self.step_and_maybe_spend(StepKind::Apply)?;

                self.frames
                    .push(Frame::AwaitFunTerm(env.clone(), argument.clone()));

                Ok(MachineState::Compute(env, function.clone().into()))
            }
            Term::Constant(x) => {
                self.step_and_maybe_spend(StepKind::Constant)?;

                Ok(MachineState::Return(Value::Con(x.clone())))
            }
            Term::Force(body) => {
                self.step_and_maybe_spend(StepKind::Force)?;

                self.frames.push(Frame::Force);

                Ok(MachineState::Compute(env, body.clone().into()))
            }
            Term::Error => Err(Error::EvaluationFailure),
            Term::Builtin(fun) => {
                self.step_and_maybe_spend(StepKind::Builtin)?;

                let runtime: BuiltinRuntime = (*fun).into();

                Ok(MachineState::Return(Value::Builtin { fun: *fun, runtime }))
            }
            Term::Constr { tag, fields } => {
                self.step_and_maybe_spend(StepKind::Constr)?;

                match fields.first() {
                    Some(_) => {
                        let field = term.child(0);
                        let resolved_fields = Vec::with_capacity(fields.len());

                        self.frames
                            .push(Frame::Constr(env.clone(), term, resolved_fields));

                        Ok(MachineState::Compute(env, field))
                    }
                    None => Ok(MachineState::Return(Value::Constr {
                        tag: *tag,
                        fields: Rc::default(),
                    })),
                }
            }
            Term::Case { constr, .. } => {
                self.step_and_maybe_spend(StepKind::Case)?;

                let constr = constr.clone();

                self.frames.push(Frame::Cases(env.clone(), term));

                Ok(MachineState::Compute(env, constr.into()))
            }
        }
    }

    #[inline(always)]
    fn return_compute(&mut self, value: Value) -> Result<MachineState, Error> {
        let Some(frame) = self.frames.pop() else {
            if self.unbudgeted_steps[9] > 0 {
                self.spend_unbudgeted_steps()?;
            }

            return Ok(MachineState::Done(value));
        };

        match frame {
            Frame::Force => self.force_evaluate(value),
            Frame::AwaitFunTerm(arg_env, arg) => {
                self.frames.push(Frame::AwaitArg(value));

                Ok(MachineState::Compute(arg_env, arg.into()))
            }
            Frame::AwaitArg(fun) => self.apply_evaluate(fun, value),
            Frame::AwaitFunValue(arg) => self.apply_evaluate(value, arg),
            Frame::Constr(env, term, mut resolved_fields) => {
                let Term::Constr { tag, fields } = term.get() else {
                    unreachable!("FrameConstr always holds a constr term")
                };

                resolved_fields.push(value);

                let next = resolved_fields.len();

                match fields.get(next) {
                    Some(_) => {
                        let field = term.child(next);

                        self.frames
                            .push(Frame::Constr(env.clone(), term, resolved_fields));

                        Ok(MachineState::Compute(env, field))
                    }
                    None => Ok(MachineState::Return(Value::Constr {
                        tag: *tag,
                        fields: Rc::new(resolved_fields.into()),
                    })),
                }
            }
            Frame::Cases(env, term) => self.case_evaluate(env, term, value),
        }
    }

    #[inline(always)]
    fn case_evaluate(
        &mut self,
        env: Env,
        term: TermRef,
        value: Value,
    ) -> Result<MachineState, Error> {
        let Term::Case { branches, .. } = term.get() else {
            unreachable!("FrameCases always holds a case term")
        };

        match value {
            // A tag beyond the platform's index range has no branch, as in
            // the reference machine (which checks it against Int's maxBound).
            Value::Constr { tag, fields } => match usize::try_from(tag)
                .ok()
                .filter(|&index| index < branches.len())
            {
                Some(index) => {
                    match Rc::try_unwrap(fields) {
                        Ok(fields) => self.transfer_arg_stack(fields.into_vec().into_iter()),
                        Err(fields) => self.transfer_arg_stack(fields.iter().cloned()),
                    }

                    Ok(MachineState::Compute(env, term.child(index)))
                }
                None => Err(Error::MissingCaseBranch(
                    branches.to_vec(),
                    Value::Constr { tag, fields },
                )),
            },
            Value::Con(constant) => {
                if self.caser == Caser::ConstrOnly {
                    return Err(Error::NonConstrScrutinized(Value::Con(constant)));
                }

                let (tag, fields, max_branches) = match constant.as_ref() {
                    Constant::Unit => (0, vec![], 1),
                    Constant::Bool(false) => (0, vec![], 2),
                    Constant::Bool(true) => (1, vec![], 2),
                    Constant::Integer(integer) => {
                        let Some(tag) = integer.to_usize() else {
                            return Err(Error::MissingCaseBranch(
                                branches.to_vec(),
                                Value::Con(constant),
                            ));
                        };

                        (tag, vec![], usize::MAX)
                    }
                    Constant::ProtoList(_, items) if items.is_empty() => (1, vec![], 2),
                    Constant::ProtoList(item_type, items) => {
                        let head = items[0].clone();
                        let tail = Constant::ProtoList(
                            item_type.clone(),
                            items.skip(1).expect("list is non-empty"),
                        );

                        (0, vec![Value::Con(head), Value::Con(tail.into())], 2)
                    }
                    Constant::ProtoPair(_, _, first, second) => (
                        0,
                        vec![Value::Con(first.clone()), Value::Con(second.clone())],
                        1,
                    ),
                    Constant::Data(Data::Constr(constr)) if self.caser == Caser::Builtins => {
                        // An index beyond `usize` has no branch either.
                        let tag = constr
                            .constr_index()
                            .as_u64()
                            .and_then(|tag| usize::try_from(tag).ok())
                            .unwrap_or(usize::MAX);
                        let fields =
                            Constant::ProtoList(Type::Data, constr.fields.as_data_list().clone());

                        (tag, vec![Value::Con(fields.into())], usize::MAX)
                    }
                    _ => return Err(Error::NonConstrScrutinized(Value::Con(constant))),
                };

                if branches.len() > max_branches {
                    return Err(Error::MissingCaseBranch(
                        branches.to_vec(),
                        Value::Con(constant),
                    ));
                }

                match branches.get(tag) {
                    Some(_) => {
                        self.transfer_arg_stack(fields.into_iter());

                        Ok(MachineState::Compute(env, term.child(tag)))
                    }
                    None => Err(Error::MissingCaseBranch(
                        branches.to_vec(),
                        Value::Con(constant),
                    )),
                }
            }
            v => Err(Error::NonConstrScrutinized(v)),
        }
    }

    #[inline(always)]
    fn force_evaluate(&mut self, value: Value) -> Result<MachineState, Error> {
        match value {
            Value::Delay(body, env) => Ok(MachineState::Compute(env, body.into())),
            Value::Builtin { fun, mut runtime } => {
                if runtime.needs_force() {
                    runtime.consume_force();

                    let res = if runtime.is_ready() {
                        self.eval_builtin_app(runtime)?
                    } else {
                        Value::Builtin { fun, runtime }
                    };

                    Ok(MachineState::Return(res))
                } else {
                    Err(Error::BuiltinTermArgumentExpected(Value::Builtin {
                        fun,
                        runtime,
                    }))
                }
            }
            rest => Err(Error::NonPolymorphicInstantiation(rest)),
        }
    }

    #[inline(always)]
    fn apply_evaluate(&mut self, function: Value, argument: Value) -> Result<MachineState, Error> {
        match function {
            Value::Lambda { body, mut env, .. } => {
                env.push(argument);

                Ok(MachineState::Compute(env, body.into()))
            }
            Value::Builtin { fun, runtime } => {
                if runtime.is_arrow() && !runtime.needs_force() {
                    let mut runtime = runtime;

                    runtime.push(argument)?;

                    let res = if runtime.is_ready() {
                        self.eval_builtin_app(runtime)?
                    } else {
                        Value::Builtin { fun, runtime }
                    };

                    Ok(MachineState::Return(res))
                } else {
                    Err(Error::UnexpectedBuiltinTermArgument(Value::Builtin {
                        fun,
                        runtime,
                    }))
                }
            }
            rest => Err(Error::NonFunctionalApplication(rest, argument)),
        }
    }

    fn eval_builtin_app(&mut self, runtime: BuiltinRuntime) -> Result<Value, Error> {
        runtime.unlift_arguments(self.semantics)?;

        let cost = runtime.to_ex_budget(&self.costs.builtin_costs, self.semantics)?;

        self.spend_budget(cost)?;

        if let Some(counter) = &mut self.spend_counter {
            let i = (runtime.fun as usize + TERM_COUNT) * 2;

            counter[i] = counter[i].saturating_add(cost.mem);
            counter[i + 1] = counter[i + 1].saturating_add(cost.cpu);
        }

        runtime.call(self.semantics, &mut self.traces)
    }

    fn lookup_var(&mut self, name: &NamedDeBruijn, env: &Env) -> Result<Value, Error> {
        env.get(usize::from(name.index))
            .cloned()
            .ok_or_else(|| Error::OpenTermEvaluated(Term::Var(name.clone().into())))
    }

    /// Pushes the fields of a scrutinised constructor as pending arguments,
    /// the first field on top.
    fn transfer_arg_stack(&mut self, args: impl DoubleEndedIterator<Item = Value>) {
        self.frames.extend(args.rev().map(Frame::AwaitFunValue));
    }

    fn step_and_maybe_spend(&mut self, step: StepKind) -> Result<(), Error> {
        let index = step as u8;
        self.unbudgeted_steps[index as usize] += 1;
        self.unbudgeted_steps[9] += 1;

        if self.unbudgeted_steps[9] >= self.slippage {
            self.spend_unbudgeted_steps()?;
        }

        Ok(())
    }

    fn spend_unbudgeted_steps(&mut self) -> Result<(), Error> {
        for i in 0..self.unbudgeted_steps.len() - 1 {
            let mut unspent_step_budget =
                self.costs.machine_costs.get(StepKind::try_from(i as u8)?);

            unspent_step_budget.occurrences(self.unbudgeted_steps[i] as i64);

            self.spend_budget(unspent_step_budget)?;

            self.unbudgeted_steps[i] = 0;

            if let Some(counter) = &mut self.spend_counter {
                counter[i * 2] = counter[i * 2].saturating_add(unspent_step_budget.mem);
                counter[i * 2 + 1] = counter[i * 2 + 1].saturating_add(unspent_step_budget.cpu);
            }
        }

        self.unbudgeted_steps[9] = 0;

        Ok(())
    }

    fn spend_budget(&mut self, spend_budget: ExBudget) -> Result<(), Error> {
        // Saturate like the reference `SatInt` budgeting: a builtin costed at
        // `maxBound` must exhaust the budget rather than overflow it.
        self.ex_budget.mem = self.ex_budget.mem.saturating_sub(spend_budget.mem);
        self.ex_budget.cpu = self.ex_budget.cpu.saturating_sub(spend_budget.cpu);

        if self.ex_budget.mem < 0 || self.ex_budget.cpu < 0 {
            Err(Error::OutOfExError(self.ex_budget))
        } else {
            Ok(())
        }
    }
}

fn check_term_for_protocol(
    language: &Language,
    protocol_major_version: u16,
    term: &Term<NamedDeBruijn>,
) -> Result<(), Error> {
    let check_availability = protocol_major_version < VAN_ROSSEM_PROTOCOL_VERSION;
    let scope_case_constr = protocol_major_version >= DIJKSTRA_PROTOCOL_VERSION;

    // Each term is paired with the number of lambdas enclosing it, or with
    // `None` when its variables are not scope-checked.
    let mut stack = vec![(term, Some(0_u64))];

    while let Some((term, depth)) = stack.pop() {
        match term {
            Term::Var(name) => {
                let index = name.index.word();

                if depth.is_some_and(|depth| index == 0 || index > depth) {
                    return Err(Error::OpenTermEvaluated(term.clone()));
                }
            }
            Term::Lambda { body, .. } => stack.push((body.as_ref(), depth.map(|depth| depth + 1))),
            Term::Delay(body) | Term::Force(body) => stack.push((body.as_ref(), depth)),
            Term::Apply { function, argument } => {
                stack.push((function.as_ref(), depth));
                stack.push((argument.as_ref(), depth));
            }
            Term::Constr { fields, .. } => {
                if fields.len() > MAX_CONSTR_FIELDS {
                    return Err(Error::ConstrTooManyFields(fields.len()));
                }

                let depth = depth.filter(|_| scope_case_constr);

                stack.extend(fields.iter().map(|field| (field, depth)));
            }
            Term::Case { constr, branches } => {
                let depth = depth.filter(|_| scope_case_constr);

                stack.push((constr.as_ref(), depth));
                stack.extend(branches.iter().map(|branch| (branch, depth)));
            }
            Term::Constant(constant) => {
                if !constant_type_fits(constant) {
                    return Err(Error::ConstantTypeTooLarge(Type::from(constant.as_ref())));
                }
            }
            Term::Builtin(fun) => {
                if check_availability && !fun.is_available_in(language, protocol_major_version) {
                    return Err(Error::BuiltinNotAvailable(*fun));
                }
            }
            Term::Error => {}
        }
    }

    Ok(())
}

/// Whether a constant's type is within the ledger's limit on the size of the
/// type tags that encode it (Plutus' `maxHeaderSize`, measured by
/// `defaultUniSize`): one per type and one per type application, so `list a`
/// takes two more than `a`, and `pair a b` three more than `a` and `b`.
fn constant_type_fits(constant: &Constant) -> bool {
    fn size(ty: &Type, budget: usize) -> Option<usize> {
        match ty {
            Type::List(item) | Type::Array(item) => size(item, budget.checked_sub(2)?),
            Type::Pair(first, second) => size(second, size(first, budget.checked_sub(3)?)?),
            _ => budget.checked_sub(1),
        }
    }

    match constant {
        Constant::ProtoList(item, _) | Constant::ProtoArray(item, _) => {
            size(item, MAX_CONSTANT_TYPE_SIZE - 2).is_some()
        }
        Constant::ProtoPair(first, second, _, _) => size(first, MAX_CONSTANT_TYPE_SIZE - 3)
            .and_then(|budget| size(second, budget))
            .is_some(),
        _ => true,
    }
}

impl From<&Constant> for Type {
    fn from(constant: &Constant) -> Self {
        match constant {
            Constant::Integer(_) => Type::Integer,
            Constant::ByteString(_) => Type::ByteString,
            Constant::String(_) => Type::String,
            Constant::Unit => Type::Unit,
            Constant::Bool(_) => Type::Bool,
            Constant::ProtoList(t, _) => Type::List(Rc::new(t.clone())),
            Constant::ProtoPair(t1, t2, _, _) => {
                Type::Pair(Rc::new(t1.clone()), Rc::new(t2.clone()))
            }
            Constant::Data(_) => Type::Data,
            Constant::ProtoArray(t, _) => Type::Array(Rc::new(t.clone())),
            Constant::Value(_) => Type::Value,
            Constant::Bls12_381G1Element(_) => Type::Bls12_381G1Element,
            Constant::Bls12_381G2Element(_) => Type::Bls12_381G2Element,
            Constant::Bls12_381MlResult(_) => Type::Bls12_381MlResult,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{rc::Rc, sync::Arc};

    use num_bigint::BigInt;

    use super::{
        CheckedProgram, Error, Machine, Trace,
        cost_model::{CostModel, ExBudget},
        runtime::Compressable,
    };
    use crate::{
        ast::{Constant, NamedDeBruijn, Program, Term, Type},
        builtins::DefaultFunction,
        data::Data,
        machine::eval_result::EvalResult,
        protocol::{
            ALONZO_PROTOCOL_VERSION, CHANG_PROTOCOL_VERSION, DIJKSTRA_PROTOCOL_VERSION,
            MAX_CONSTR_FIELDS, PLOMIN_PROTOCOL_VERSION, VAN_ROSSEM_PROTOCOL_VERSION,
            VASIL_PROTOCOL_VERSION, language_introduced_in,
        },
    };
    use pallas_primitives::conway::Language;
    use strum::IntoEnumIterator;

    #[test]
    fn scope_checked_as_the_ledger_does() {
        use crate::ast::DeBruijn;

        let var = |index: u64| {
            Term::Var(
                NamedDeBruijn {
                    text: "x".to_string(),
                    index: DeBruijn::from_word(index),
                }
                .into(),
            )
        };
        let lambda = |body: Term<NamedDeBruijn>| Term::Lambda {
            parameter_name: NamedDeBruijn {
                text: "y".to_string(),
                index: DeBruijn::new(0),
            }
            .into(),
            body: body.into(),
        };
        let unit = || Term::Constant(Constant::Unit.into());
        let untaken_branch = |branch: Term<NamedDeBruijn>| Term::Case {
            constr: Term::Constr {
                tag: 0,
                fields: vec![],
            }
            .into(),
            branches: vec![unit(), branch],
        };
        let eval = |term: Term<NamedDeBruijn>, protocol_major_version: u16| {
            Program {
                version: (1, 1, 0),
                term,
            }
            .eval_version_with_protocol(
                ExBudget::max(),
                &Language::PlutusV3,
                protocol_major_version,
            )
            .result()
        };

        // A free variable that evaluation would never reach, outside of any
        // constr or case: under a delay that is not forced, in an unused
        // argument, or under a lambda that is never applied.
        for term in [
            Term::Delay(var(1).into()),
            lambda(unit()).apply(Term::Delay(var(1).into())),
            lambda(var(1).apply(var(2))),
            lambda(var(1).apply(var(1 << 32))),
        ] {
            for protocol_major_version in [VAN_ROSSEM_PROTOCOL_VERSION, DIJKSTRA_PROTOCOL_VERSION] {
                assert!(
                    matches!(
                        eval(term.clone(), protocol_major_version),
                        Err(Error::OpenTermEvaluated(_))
                    ),
                    "{} at {protocol_major_version}",
                    term.to_pretty()
                );
            }
        }

        // Before Dijkstra the ledger does not scope-check inside constr and
        // case, so a free variable there, with any index, only fails the
        // program if evaluation reaches it (as checked against the Haskell
        // ledger API at plutus 1b03c165).
        for term in [
            untaken_branch(var(1)),
            untaken_branch(var(0)),
            untaken_branch(var(1 << 32)),
            untaken_branch(var(u64::MAX)),
            Term::Case {
                constr: Term::Constr {
                    tag: 0,
                    fields: vec![lambda(var(2))],
                }
                .into(),
                branches: vec![lambda(unit())],
            },
            lambda(unit()).apply(lambda(Term::Constr {
                tag: 0,
                fields: vec![var(4)],
            })),
        ] {
            assert_eq!(
                eval(term.clone(), VAN_ROSSEM_PROTOCOL_VERSION),
                Ok(unit()),
                "{}",
                term.to_pretty()
            );
            assert!(
                matches!(
                    eval(term.clone(), DIJKSTRA_PROTOCOL_VERSION),
                    Err(Error::OpenTermEvaluated(_))
                ),
                "{}",
                term.to_pretty()
            );
        }

        // Evaluating one fails all the same.
        for term in [
            Term::Case {
                constr: Term::Constr {
                    tag: 1,
                    fields: vec![],
                }
                .into(),
                branches: vec![unit(), var(1 << 32)],
            },
            Term::Case {
                constr: var(1).into(),
                branches: vec![unit()],
            },
        ] {
            assert!(
                matches!(
                    eval(term.clone(), VAN_ROSSEM_PROTOCOL_VERSION),
                    Err(Error::OpenTermEvaluated(_))
                ),
                "{}",
                term.to_pretty()
            );
        }

        // Closed, for comparison.
        assert!(eval(lambda(var(1)), DIJKSTRA_PROTOCOL_VERSION).is_ok());
    }

    #[test]
    fn builtins_unavailable_before_they_are_introduced() {
        // A builtin that evaluation never reaches is rejected all the same.
        let latent = |fun| Program::<NamedDeBruijn> {
            version: (1, 0, 0),
            term: Term::Builtin(fun).delay(),
        };

        for language in [Language::PlutusV1, Language::PlutusV2, Language::PlutusV3] {
            for fun in DefaultFunction::iter() {
                let introduced_in = fun.introduced_in(&language);
                let eval = |protocol_major_version| {
                    latent(fun)
                        .eval_version_with_protocol(
                            ExBudget::default(),
                            &language,
                            protocol_major_version,
                        )
                        .result()
                };

                if introduced_in > language_introduced_in(&language) {
                    assert_eq!(
                        eval(introduced_in - 1),
                        Err(Error::BuiltinNotAvailable(fun)),
                        "{fun} in {language:?}"
                    );
                }
                assert!(eval(introduced_in).is_ok(), "{fun} in {language:?}");
            }
        }
    }

    #[test]
    fn constants_of_any_type_available_in_every_language() {
        // Unlike builtins, constant types are not tied to protocol versions:
        // the ledger decodes array and Value constants whenever it decodes
        // scripts of the language at all (plutus 1b03c165).
        for constant in [
            "(con (array integer) [1, 2])",
            "(con value [(#aa, [(#aa, 1)])])",
        ] {
            // Steps cost more in semantics variant A than in C.
            for (language, protocol_major_version, cpu) in [
                (Language::PlutusV1, ALONZO_PROTOCOL_VERSION, 23100),
                (Language::PlutusV2, VASIL_PROTOCOL_VERSION, 23100),
                (Language::PlutusV3, CHANG_PROTOCOL_VERSION, 16100),
            ] {
                let program =
                    crate::parser::program(&format!("(program 1.0.0 {constant})")).unwrap();
                let result = Program::<NamedDeBruijn>::try_from(program)
                    .unwrap()
                    .eval_version_with_protocol(
                        ExBudget::default(),
                        &language,
                        protocol_major_version,
                    );

                assert!(result.result().is_ok(), "{constant} in {language:?}");
                assert_eq!(result.cost(), ExBudget { mem: 200, cpu });
            }
        }
    }
    #[test]
    fn exp_mod_integer_modulus_bound_matches_plutus() {
        let modulus = |m: BigInt| {
            let program = crate::parser::program(&format!(
                "(program 1.1.0 [(builtin expModInteger) (con integer 2) (con integer 3) (con integer {m})])"
            ))
            .unwrap();

            Program::<NamedDeBruijn>::try_from(program)
                .unwrap()
                .eval_version_with_protocol(
                    ExBudget::max(),
                    &Language::PlutusV3,
                    VAN_ROSSEM_PROTOCOL_VERSION,
                )
        };
        let two = BigInt::from(2);

        // Expected results and costs from the reference evaluator (plutus
        // 1b03c165, semantics variant E). A modulus beyond 2^8191 - 1 fails, but
        // only after being charged for: the cost comes before the denotation.
        let largest = modulus(two.pow(8191) - 1);
        assert_eq!(
            largest.result().unwrap(),
            Term::Constant(Constant::Integer(8.into()).into())
        );
        assert_eq!(
            largest.cost(),
            ExBudget {
                mem: 928,
                cpu: 901_087_765
            }
        );

        for (m, cost) in [
            (
                two.pow(8191),
                ExBudget {
                    mem: 228,
                    cpu: 900_975_765,
                },
            ),
            (
                two.pow(8192),
                ExBudget {
                    mem: 229,
                    cpu: 914_865_470,
                },
            ),
        ] {
            let result = modulus(m);
            assert!(
                matches!(result.result(), Err(Error::OutsideNaturalBounds(..))),
                "{:?}",
                result.result()
            );
            assert_eq!(result.cost(), cost);
        }
    }

    #[test]
    fn data_like_the_ledger_before_and_at_van_rossem() {
        use crate::{ast::DeBruijn, protocol::PLOMIN_PROTOCOL_VERSION};

        // Plutus V3 programs (flat, without the CBOR wrapper) with what the
        // Haskell ledger API makes of them at protocol versions 10 and 11: the
        // result, or none if evaluation fails, and the cost (plutus 1b03c165,
        // `mkTermToEvaluate` and `evaluateTerm counting`).
        //
        // Before protocol version 11, `constrData` takes any integer as the
        // index, which the Data builtins then handle like any other; from it,
        // only a 64-bit word. `serialiseData` encodes the value, choosing tags
        // and integer encodings afresh, and `equalsData` compares integers by
        // value, however the Data constants they are given are encoded.
        let cases = [
            (
                "constrData 2^64",
                "0101003374a904040404040404040400225eb801",
                [
                    (
                        Some("(con data (Constr 18446744073709551616 []))"),
                        102251,
                        632,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "constrData -1",
                "0101003374a9000a5eb801",
                [
                    (Some("(con data (Constr -1 []))"), 102251, 632),
                    (None, 100, 100),
                ],
            ),
            (
                "constrData 2^64-1",
                "0101003374a907f7fffffffffffffff81a5eb801",
                [
                    (
                        Some("(con data (Constr 18446744073709551615 []))"),
                        102251,
                        632,
                    ),
                    (
                        Some("(con data (Constr 18446744073709551615 []))"),
                        102251,
                        632,
                    ),
                ],
            ),
            (
                "serialiseData constrData 2^64",
                "010100376666e9520808080808080808080044bd7001",
                [
                    (
                        Some("(con bytestring #d86682c24901000000000000000080)"),
                        1943005,
                        840,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData constrData -1",
                "010100376666e9520014bd7001",
                [
                    (Some("(con bytestring #d866822080)"), 1943005, 840),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData constrData -2^64",
                "010100376666e9520ffffffffffffffffff034bd7001",
                [
                    (
                        Some("(con bytestring #d866823bffffffffffffffff80)"),
                        1943005,
                        840,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData constrData -2^64-1",
                "010100376666e9520818080808080808080044bd7001",
                [
                    (
                        Some("(con bytestring #d86682c34901000000000000000080)"),
                        1943005,
                        840,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData constrData 2^200 [I 1]",
                "010100376666e952080808080808080808080808080808080808080808080808080808080204bd708101010001",
                [
                    (
                        Some(
                            "(con bytestring #d86682c2581a01000000000000000000000000000000000000000000000000009f01ff)",
                        ),
                        3009565,
                        850,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData constrData 2^520",
                "010100376666e95208080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080084bd7001",
                [
                    (
                        Some(
                            "(con bytestring #d86682c2584201000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080)",
                        ),
                        1943005,
                        840,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "serialiseData listData [constrData 2^64]",
                "01010037666e9ccd5d019ba5482020202020202020200112f5c097ae01",
                [
                    (
                        Some("(con bytestring #9fd86682c24901000000000000000080ff)"),
                        3014467,
                        1612,
                    ),
                    (None, 100, 100),
                ],
            ),
            (
                "fstPair unConstrData constrData 2^64",
                "01010035573a6ea8cdd2a410101010101010101000897ae001",
                [
                    (Some("(con integer 18446744073709551616)"), 364734, 1296),
                    (None, 100, 100),
                ],
            ),
            (
                "fstPair unConstrData constrData -5",
                "01010035573a6ea8cdd2a401297ae001",
                [(Some("(con integer -5)"), 364734, 1296), (None, 100, 100)],
            ),
            (
                "equalsData constrData 2^64 itself",
                "0101003375e66e9520808080808080808080044bd7019ba5482020202020202020200112f5c1",
                [(Some("(con bool True)"), 1259666, 1465), (None, 100, 100)],
            ),
            (
                "equalsData constrData 2^64 vs 0",
                "0101003375e66e9520808080808080808080044bd7019ba5480012f5c1",
                [(Some("(con bool False)"), 1259666, 1465), (None, 100, 100)],
            ),
            (
                "equalsData constrData -1 vs 2^64-1",
                "0101003375e66e9520014bd7019ba5483fbfffffffffffffffc0d2f5c1",
                [(Some("(con bool False)"), 1259666, 1465), (None, 100, 100)],
            ),
            (
                "chooseData constrData 2^64",
                "010100333333574866e9520808080808080808080044bd702400490022400c9004240141",
                [(Some("(con integer 1)"), 404626, 1964), (None, 100, 100)],
            ),
            (
                "serialiseData constrData 127",
                "010100376666e9520fe014bd7001",
                [
                    (Some("(con bytestring #d9057880)"), 1943005, 840),
                    (Some("(con bytestring #d9057880)"), 1943005, 840),
                ],
            ),
            (
                "serialiseData constrData 128",
                "010100376666e952080024bd7001",
                [
                    (Some("(con bytestring #d86682188080)"), 1943005, 840),
                    (Some("(con bytestring #d86682188080)"), 1943005, 840),
                ],
            ),
            (
                "serialiseData 102-form index 0",
                "0101003766980105d8668200800001",
                [
                    (Some("(con bytestring #d87980)"), 1856854, 408),
                    (Some("(con bytestring #d87980)"), 1856854, 408),
                ],
            ),
            (
                "serialiseData 102-form index 6",
                "0101003766980105d8668206800001",
                [
                    (Some("(con bytestring #d87f80)"), 1856854, 408),
                    (Some("(con bytestring #d87f80)"), 1856854, 408),
                ],
            ),
            (
                "serialiseData 102-form index 127",
                "0101003766980106d86682187f800001",
                [
                    (Some("(con bytestring #d9057880)"), 1856854, 408),
                    (Some("(con bytestring #d9057880)"), 1856854, 408),
                ],
            ),
            (
                "serialiseData bignum 1",
                "0101003766980103c241010001",
                [
                    (Some("(con bytestring #01)"), 2070166, 410),
                    (Some("(con bytestring #01)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData bignum 1 padded",
                "0101003766980104c24200010001",
                [
                    (Some("(con bytestring #01)"), 2070166, 410),
                    (Some("(con bytestring #01)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData bignum 0 empty",
                "0101003766980102c2400001",
                [
                    (Some("(con bytestring #00)"), 2070166, 410),
                    (Some("(con bytestring #00)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData negative bignum -1",
                "0101003766980103c341000001",
                [
                    (Some("(con bytestring #20)"), 2070166, 410),
                    (Some("(con bytestring #20)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData negative bignum -1 empty",
                "0101003766980102c3400001",
                [
                    (Some("(con bytestring #20)"), 2070166, 410),
                    (Some("(con bytestring #20)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData bignum 2^64",
                "010100376698010bc2490100000000000000000001",
                [
                    (
                        Some("(con bytestring #c249010000000000000000)"),
                        2283478,
                        412,
                    ),
                    (
                        Some("(con bytestring #c249010000000000000000)"),
                        2283478,
                        412,
                    ),
                ],
            ),
            (
                "serialiseData bignum 2^64 padded",
                "010100376698010cc24a000100000000000000000001",
                [
                    (
                        Some("(con bytestring #c249010000000000000000)"),
                        2283478,
                        412,
                    ),
                    (
                        Some("(con bytestring #c249010000000000000000)"),
                        2283478,
                        412,
                    ),
                ],
            ),
            (
                "serialiseData bignum 2^64-1",
                "010100376698010ac248ffffffffffffffff0001",
                [
                    (Some("(con bytestring #1bffffffffffffffff)"), 2070166, 410),
                    (Some("(con bytestring #1bffffffffffffffff)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData int 1",
                "0101003766980101010001",
                [
                    (Some("(con bytestring #01)"), 2070166, 410),
                    (Some("(con bytestring #01)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData bytes #01",
                "010100376698010241010001",
                [
                    (Some("(con bytestring #4101)"), 2070166, 410),
                    (Some("(con bytestring #4101)"), 2070166, 410),
                ],
            ),
            (
                "serialiseData indefinite map",
                "0101003766980104bf0102ff0001",
                [
                    (Some("(con bytestring #a10102)"), 3989974, 428),
                    (Some("(con bytestring #a10102)"), 3989974, 428),
                ],
            ),
            (
                "equalsData bignum -1 vs -1",
                "0101003375e98103c34100004c0101200001",
                [
                    (Some("(con bool True)"), 1114643, 601),
                    (Some("(con bool True)"), 1114643, 601),
                ],
            ),
            (
                "equalsData bignum -1 empty vs -1",
                "0101003375e98102c340004c0101200001",
                [
                    (Some("(con bool True)"), 1114643, 601),
                    (Some("(con bool True)"), 1114643, 601),
                ],
            ),
            (
                "equalsData bignum -6 vs -5",
                "0101003375e98103c34105004c0101240001",
                [
                    (Some("(con bool False)"), 1114643, 601),
                    (Some("(con bool False)"), 1114643, 601),
                ],
            ),
            (
                "equalsData bignum -6 vs -6",
                "0101003375e98103c34105004c0101250001",
                [
                    (Some("(con bool True)"), 1114643, 601),
                    (Some("(con bool True)"), 1114643, 601),
                ],
            ),
            (
                "equalsData bignum 1 padded vs 1",
                "0101003375e98104c2420001004c0101010001",
                [
                    (Some("(con bool True)"), 1114643, 601),
                    (Some("(con bool True)"), 1114643, 601),
                ],
            ),
            (
                "equalsData 102-form 0 vs 121",
                "0101003375e98105d866820080004c0103d879800001",
                [
                    (Some("(con bool True)"), 1087364, 601),
                    (Some("(con bool True)"), 1087364, 601),
                ],
            ),
            (
                "unIData negative bignum -1 empty",
                "010100375a980102c3400001",
                [
                    (Some("(con integer -1)"), 68844, 432),
                    (Some("(con integer -1)"), 68844, 432),
                ],
            ),
        ];

        for (name, flat, outcomes) in cases {
            let bytes = hex::decode(flat).unwrap();
            let program =
                Program::<NamedDeBruijn>::from(Program::<DeBruijn>::from_flat(&bytes).unwrap());

            for (protocol_version, (expected, cpu, mem)) in
                [PLOMIN_PROTOCOL_VERSION, VAN_ROSSEM_PROTOCOL_VERSION]
                    .into_iter()
                    .zip(outcomes)
            {
                let result = program.clone().eval_version_with_protocol(
                    ExBudget::max(),
                    &Language::PlutusV3,
                    protocol_version,
                );
                let cost = result.cost();

                match expected {
                    Some(expected) => {
                        let expected =
                            crate::parser::program(&format!("(program 1.1.0 {expected})")).unwrap();
                        let expected = Program::<NamedDeBruijn>::try_from(expected).unwrap().term;

                        assert_eq!(
                            result.result(),
                            Ok(expected),
                            "{name} at {protocol_version}"
                        );
                    }
                    None => assert!(
                        matches!(
                            result.result(),
                            Err(Error::IntegerOutOfWord64Range(
                                DefaultFunction::ConstrData,
                                _
                            ))
                        ),
                        "{name} at {protocol_version}"
                    ),
                }
                assert_eq!(
                    (cost.cpu, cost.mem),
                    (cpu, mem),
                    "{name} at {protocol_version}"
                );
            }
        }
    }

    #[test]
    fn builtin_arguments_unlift_like_plutus() {
        let eval = |language: &Language, term: &str| {
            let version = match language {
                Language::PlutusV3 => "1.1.0",
                _ => "1.0.0",
            };
            let program = crate::parser::program(&format!("(program {version} {term})")).unwrap();

            Program::<NamedDeBruijn>::try_from(program)
                .unwrap()
                .eval_version_with_protocol(ExBudget::max(), language, VAN_ROSSEM_PROTOCOL_VERSION)
        };
        let bound = BigInt::from(2).pow(262143);
        let scalar_bound = BigInt::from(2).pow(4095);
        let bytes = |n: usize| format!("#{}", "00".repeat(n));
        let miller_loop = "[(builtin bls12_381_millerLoop) (con bls12_381_G1_element 0x97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb) (con bls12_381_G2_element 0x93e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d055d042b7e024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbefd48056c8c121bdb8)]";
        let g1 = "(con bls12_381_G1_element 0x97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb)";

        // Expected outcomes (`Err` naming the error) and costs from the
        // reference evaluator (plutus 1b03c165): semantics variant E for
        // PlutusV3 and D for PlutusV2. An argument that does not unlift fails
        // the application once the builtin is saturated, before it is costed;
        // a costing of 100/100 is the machine's startup cost alone.
        let v3 = Language::PlutusV3;
        let v2 = Language::PlutusV2;
        type Case<'a> = (&'a Language, String, Result<(), &'a str>, i64, i64);

        let cases: Vec<Case> = vec![
            (
                &v3,
                format!("[(builtin addInteger) (con integer {}) (con integer 1)]", &bound - 1),
                Ok(()),
                1_901_208,
                4697,
            ),
            (
                &v3,
                format!("[(builtin addInteger) (con integer {bound}) (con integer 1)]"),
                Err("IntegerOutOfBounds"),
                100,
                100,
            ),
            (
                &v3,
                format!("[(builtin lessThanInteger) (con integer {}) (con integer 1)]", -&bound - 1),
                Err("IntegerOutOfBounds"),
                100,
                100,
            ),
            (
                &v3,
                format!("[(builtin equalsInteger) (con integer {bound}) (con integer 1)]"),
                Ok(()),
                132_433,
                601,
            ),
            (
                &v2,
                format!("[(builtin addInteger) (con integer {bound}) (con integer 1)]"),
                Err("IntegerOutOfBounds"),
                100,
                100,
            ),
            (
                &v3,
                format!("[(builtin appendByteString) (con bytestring {}) (con bytestring #)]", bytes(65536)),
                Ok(()),
                1_498_489,
                8793,
            ),
            (
                &v3,
                format!("[(builtin appendByteString) (con bytestring {}) (con bytestring #)]", bytes(65537)),
                Err("ByteStringTooLong"),
                100,
                100,
            ),
            (
                &v3,
                format!("[(builtin lengthOfByteString) (con bytestring {})]", bytes(65537)),
                Ok(()),
                70_200,
                410,
            ),
            (
                &v3,
                "[(builtin consByteString) (con integer 256) (con bytestring #)]".to_string(),
                Err("ByteStringConsNotAByte"),
                100,
                100,
            ),
            (
                &v2,
                "[(builtin consByteString) (con integer 256) (con bytestring #)]".to_string(),
                Ok(()),
                152_288,
                602,
            ),
            (
                &v3,
                "[(builtin sliceByteString) (con integer 9223372036854775808) (con integer 1) (con bytestring #00)]".to_string(),
                Err("IntegerOutOfInt64Range"),
                100,
                100,
            ),
            (
                &v2,
                "[(builtin shiftByteString) (con bytestring #00) (con integer 9223372036854775808)]".to_string(),
                Err("IntegerOutOfInt64Range"),
                100,
                100,
            ),
            (
                &v3,
                "[(force (builtin indexArray)) (con (array integer) [1]) (con integer 9223372036854775808)]".to_string(),
                Err("IntegerOutOfInt64Range"),
                100,
                100,
            ),
            (
                &v3,
                "[(builtin constrData) (con integer 18446744073709551615) (con (list data) [])]".to_string(),
                Ok(()),
                102_251,
                632,
            ),
            (
                &v3,
                "[(builtin constrData) (con integer 18446744073709551616) (con (list data) [])]".to_string(),
                Err("IntegerOutOfWord64Range"),
                100,
                100,
            ),
            (
                &v3,
                "[(builtin replicateByte) (con integer 1) (con integer 256)]".to_string(),
                Err("OutsideByteBounds"),
                100,
                100,
            ),
            (
                &v3,
                "[(builtin integerToByteString) (con bool True) (con integer -1) (con integer 0)]".to_string(),
                Err("IntegerToByteStringNegativeSize"),
                1_322_707,
                101,
            ),
            (
                &v3,
                format!("[(builtin writeBits) (con bytestring {}) (con (list integer) [0]) (con bool True)]", bytes(4096)),
                Ok(()),
                412_093,
                1312,
            ),
            (
                &v3,
                format!("[(builtin writeBits) (con bytestring {}) (con (list integer) [0]) (con bool True)]", bytes(4097)),
                Err("ByteStringTooLong"),
                300_093,
                613,
            ),
            (
                &v3,
                "[(builtin writeBits) (con bytestring #00) (con (list bool) []) (con bool True)]".to_string(),
                Err("TypeMismatch"),
                100,
                100,
            ),
            (
                &v3,
                format!("[(builtin bls12_381_G1_scalarMul) (con integer {}) {g1}]", &scalar_bound - 1),
                Ok(()),
                77_080_658,
                618,
            ),
            (
                &v3,
                format!("[(builtin bls12_381_G1_scalarMul) (con integer {scalar_bound}) {g1}]"),
                Err("MsmScalarOutOfBounds"),
                77_000_658,
                118,
            ),
            // The second argument is evaluated, and charged for, before the
            // first one fails to unlift.
            (
                &v3,
                format!("[(builtin bls12_381_mulMlResult) (con unit ()) {miller_loop}]"),
                Err("TypeMismatch"),
                254_006_373,
                172,
            ),
            (
                &v3,
                "[(builtin addInteger) (lam x x) (con integer 1)]".to_string(),
                Err("NotAConstant"),
                100,
                100,
            ),
            // A partial application is never unlifted.
            (
                &v3,
                "[(lam f (con integer 1)) [(builtin addInteger) (con string \"x\")]]".to_string(),
                Ok(()),
                96_100,
                700,
            ),
            // Polymorphic constants are checked by the builtin, once costed.
            (
                &v3,
                "[(force (builtin headList)) (con integer 1)]".to_string(),
                Err("ListTypeMismatch"),
                83_250,
                132,
            ),
            (
                &v3,
                "[(force (builtin indexArray)) (con (list integer) [1]) (con integer 0)]".to_string(),
                Err("ArrayTypeMismatch"),
                232_110,
                132,
            ),
        ];

        for (language, term, expected, cpu, mem) in cases {
            let term_prefix = &term[..term.len().min(80)];
            let result = eval(language, &term);

            match (expected, result.result()) {
                (Ok(()), Ok(_)) => {}
                (Err(name), Err(e)) if format!("{e:?}").starts_with(name) => {}
                (expected, actual) => {
                    panic!("{term_prefix}: expected {expected:?}, got {actual:?}")
                }
            }
            assert_eq!(result.cost(), ExBudget { mem, cpu }, "{term_prefix}");
        }
    }

    #[test]
    fn add_big_ints() {
        let program: Program<NamedDeBruijn> = Program {
            version: (0, 0, 0),
            term: Term::Apply {
                function: Term::Apply {
                    function: Term::Builtin(DefaultFunction::AddInteger).into(),
                    argument: Term::Constant(Constant::Integer(i128::MAX.into()).into()).into(),
                }
                .into(),
                argument: Term::Constant(Constant::Integer(i128::MAX.into()).into()).into(),
            },
        };

        let eval_result = program.eval(ExBudget::default());

        let term = eval_result.result().unwrap();

        assert_eq!(
            term,
            Term::Constant(
                Constant::Integer(
                    Into::<BigInt>::into(i128::MAX) + Into::<BigInt>::into(i128::MAX)
                )
                .into()
            )
        );
    }

    #[test]
    fn divide_integer() {
        let make_program = |fun: DefaultFunction, n: i32, m: i32| Program::<NamedDeBruijn> {
            version: (0, 0, 0),
            term: Term::Apply {
                function: Term::Apply {
                    function: Term::Builtin(fun).into(),
                    argument: Term::Constant(Constant::Integer(n.into()).into()).into(),
                }
                .into(),
                argument: Term::Constant(Constant::Integer(m.into()).into()).into(),
            },
        };

        let test_data = vec![
            (DefaultFunction::DivideInteger, 8, 3, 2),
            (DefaultFunction::DivideInteger, 8, -3, -3),
            (DefaultFunction::DivideInteger, -8, 3, -3),
            (DefaultFunction::DivideInteger, -8, -3, 2),
            (DefaultFunction::QuotientInteger, 8, 3, 2),
            (DefaultFunction::QuotientInteger, 8, -3, -2),
            (DefaultFunction::QuotientInteger, -8, 3, -2),
            (DefaultFunction::QuotientInteger, -8, -3, 2),
            (DefaultFunction::RemainderInteger, 8, 3, 2),
            (DefaultFunction::RemainderInteger, 8, -3, 2),
            (DefaultFunction::RemainderInteger, -8, 3, -2),
            (DefaultFunction::RemainderInteger, -8, -3, -2),
            (DefaultFunction::ModInteger, 8, 3, 2),
            (DefaultFunction::ModInteger, 8, -3, -1),
            (DefaultFunction::ModInteger, -8, 3, 1),
            (DefaultFunction::ModInteger, -8, -3, -2),
        ];

        for (fun, n, m, result) in test_data {
            let eval_result = make_program(fun, n, m).eval(ExBudget::default());

            assert_eq!(
                eval_result.result().unwrap(),
                Term::Constant(Constant::Integer(result.into()).into())
            );
        }
    }

    #[test]
    fn case_constr_case_0() {
        let make_program =
            |fun: DefaultFunction, tag: u64, n: i32, m: i32| Program::<NamedDeBruijn> {
                version: (0, 0, 0),
                term: Term::Case {
                    constr: Term::Constr {
                        tag,
                        fields: vec![
                            Term::Constant(Constant::Integer(n.into()).into()),
                            Term::Constant(Constant::Integer(m.into()).into()),
                        ],
                    }
                    .into(),
                    branches: vec![Term::Builtin(fun), Term::subtract_integer()],
                },
            };

        let test_data = vec![
            (DefaultFunction::AddInteger, 0, 8, 3, 11),
            (DefaultFunction::AddInteger, 1, 8, 3, 5),
        ];

        for (fun, tag, n, m, result) in test_data {
            let eval_result = make_program(fun, tag, n, m).eval(ExBudget::max());

            assert_eq!(
                eval_result.result().unwrap(),
                Term::Constant(Constant::Integer(result.into()).into())
            );
        }
    }

    #[test]
    fn case_constr_tag_beyond_branches_is_missing_branch() {
        for tag in [3, u32::MAX as u64 + 1, i64::MAX as u64 + 1, u64::MAX] {
            let program = Program::<NamedDeBruijn> {
                version: (1, 1, 0),
                term: Term::Case {
                    constr: Term::Constr {
                        tag,
                        fields: vec![],
                    }
                    .into(),
                    branches: vec![Term::integer(5.into()); 3],
                },
            };

            assert!(
                matches!(
                    program.eval(ExBudget::max()).result(),
                    Err(Error::MissingCaseBranch(..))
                ),
                "{tag}"
            );
        }
    }

    #[test]
    fn case_constr_case_1() {
        let make_program = |tag: u64| Program::<NamedDeBruijn> {
            version: (0, 0, 0),
            term: Term::Case {
                constr: Term::Constr {
                    tag,
                    fields: vec![],
                }
                .into(),
                branches: vec![
                    Term::integer(5.into()),
                    Term::integer(10.into()),
                    Term::integer(15.into()),
                ],
            },
        };

        let test_data = vec![(0, 5), (1, 10), (2, 15)];

        for (tag, result) in test_data {
            let eval_result = make_program(tag).eval(ExBudget::max());

            assert_eq!(
                eval_result.result().unwrap(),
                Term::Constant(Constant::Integer(result.into()).into())
            );
        }
    }

    #[test]
    fn bls_g1_add_associative() {
        let a = blst::blst_p1::uncompress(&[
            0xab, 0xd6, 0x18, 0x64, 0xf5, 0x19, 0x74, 0x80, 0x32, 0x55, 0x1e, 0x42, 0xe0, 0xac,
            0x41, 0x7f, 0xd8, 0x28, 0xf0, 0x79, 0x45, 0x4e, 0x3e, 0x3c, 0x98, 0x91, 0xc5, 0xc2,
            0x9e, 0xd7, 0xf1, 0x0b, 0xde, 0xcc, 0x04, 0x68, 0x54, 0xe3, 0x93, 0x1c, 0xb7, 0x00,
            0x27, 0x79, 0xbd, 0x76, 0xd7, 0x1f,
        ])
        .unwrap();

        let b = blst::blst_p1::uncompress(&[
            0x95, 0x0d, 0xfd, 0x33, 0xda, 0x26, 0x82, 0x26, 0x0c, 0x76, 0x03, 0x8d, 0xfb, 0x8b,
            0xad, 0x6e, 0x84, 0xae, 0x9d, 0x59, 0x9a, 0x3c, 0x15, 0x18, 0x15, 0x94, 0x5a, 0xc1,
            0xe6, 0xef, 0x6b, 0x10, 0x27, 0xcd, 0x91, 0x7f, 0x39, 0x07, 0x47, 0x9d, 0x20, 0xd6,
            0x36, 0xce, 0x43, 0x7a, 0x41, 0xf5,
        ])
        .unwrap();

        let c = blst::blst_p1::uncompress(&[
            0xb9, 0x62, 0xfd, 0x0c, 0xc8, 0x10, 0x48, 0xe0, 0xcf, 0x75, 0x57, 0xbf, 0x3e, 0x4b,
            0x6e, 0xdc, 0x5a, 0xb4, 0xbf, 0xb3, 0xdc, 0x87, 0xf8, 0x3a, 0xf4, 0x28, 0xb6, 0x30,
            0x07, 0x27, 0xb1, 0x39, 0xc4, 0x04, 0xab, 0x15, 0x9b, 0xdf, 0x2e, 0xae, 0xa3, 0xf6,
            0x49, 0x90, 0x34, 0x21, 0x53, 0x7f,
        ])
        .unwrap();

        let term: Term<NamedDeBruijn> = Term::bls12_381_g1_equal()
            .apply(
                Term::bls12_381_g1_add().apply(Term::bls12_381_g1(a)).apply(
                    Term::bls12_381_g1_add()
                        .apply(Term::bls12_381_g1(b))
                        .apply(Term::bls12_381_g1(c)),
                ),
            )
            .apply(
                Term::bls12_381_g1_add()
                    .apply(
                        Term::bls12_381_g1_add()
                            .apply(Term::bls12_381_g1(a))
                            .apply(Term::bls12_381_g1(b)),
                    )
                    .apply(Term::bls12_381_g1(c)),
            );

        let program = Program {
            version: (1, 0, 0),
            term,
        };

        let eval_result = program.eval(Default::default());

        let final_term = eval_result.result().unwrap();

        assert_eq!(final_term, Term::bool(true))
    }

    #[test]
    fn bls_g2_add_associative() {
        let a = blst::blst_p1::uncompress(&[
            0xab, 0xd6, 0x18, 0x64, 0xf5, 0x19, 0x74, 0x80, 0x32, 0x55, 0x1e, 0x42, 0xe0, 0xac,
            0x41, 0x7f, 0xd8, 0x28, 0xf0, 0x79, 0x45, 0x4e, 0x3e, 0x3c, 0x98, 0x91, 0xc5, 0xc2,
            0x9e, 0xd7, 0xf1, 0x0b, 0xde, 0xcc, 0x04, 0x68, 0x54, 0xe3, 0x93, 0x1c, 0xb7, 0x00,
            0x27, 0x79, 0xbd, 0x76, 0xd7, 0x1f,
        ])
        .unwrap();

        let b = blst::blst_p1::uncompress(&[
            0x95, 0x0d, 0xfd, 0x33, 0xda, 0x26, 0x82, 0x26, 0x0c, 0x76, 0x03, 0x8d, 0xfb, 0x8b,
            0xad, 0x6e, 0x84, 0xae, 0x9d, 0x59, 0x9a, 0x3c, 0x15, 0x18, 0x15, 0x94, 0x5a, 0xc1,
            0xe6, 0xef, 0x6b, 0x10, 0x27, 0xcd, 0x91, 0x7f, 0x39, 0x07, 0x47, 0x9d, 0x20, 0xd6,
            0x36, 0xce, 0x43, 0x7a, 0x41, 0xf5,
        ])
        .unwrap();

        let c = blst::blst_p1::uncompress(&[
            0xb9, 0x62, 0xfd, 0x0c, 0xc8, 0x10, 0x48, 0xe0, 0xcf, 0x75, 0x57, 0xbf, 0x3e, 0x4b,
            0x6e, 0xdc, 0x5a, 0xb4, 0xbf, 0xb3, 0xdc, 0x87, 0xf8, 0x3a, 0xf4, 0x28, 0xb6, 0x30,
            0x07, 0x27, 0xb1, 0x39, 0xc4, 0x04, 0xab, 0x15, 0x9b, 0xdf, 0x2e, 0xae, 0xa3, 0xf6,
            0x49, 0x90, 0x34, 0x21, 0x53, 0x7f,
        ])
        .unwrap();

        let term: Term<NamedDeBruijn> = Term::bls12_381_g1_equal()
            .apply(
                Term::bls12_381_g1_add().apply(Term::bls12_381_g1(a)).apply(
                    Term::bls12_381_g1_add()
                        .apply(Term::bls12_381_g1(b))
                        .apply(Term::bls12_381_g1(c)),
                ),
            )
            .apply(
                Term::bls12_381_g1_add()
                    .apply(
                        Term::bls12_381_g1_add()
                            .apply(Term::bls12_381_g1(a))
                            .apply(Term::bls12_381_g1(b)),
                    )
                    .apply(Term::bls12_381_g1(c)),
            );

        let program = Program {
            version: (1, 0, 0),
            term,
        };

        let eval_result = program.eval(Default::default());

        let final_term = eval_result.result().unwrap();

        assert_eq!(final_term, Term::bool(true))
    }

    #[test]
    fn failed_run_drops_pending_frames() {
        // `[(lam x x) (error)]` fails while the lambda still awaits its argument.
        let term: Term<NamedDeBruijn> = Term::Apply {
            function: Term::Lambda {
                parameter_name: NamedDeBruijn {
                    text: "x".to_string(),
                    index: 0.into(),
                }
                .into(),
                body: Term::Var(
                    NamedDeBruijn {
                        text: "x".to_string(),
                        index: 1.into(),
                    }
                    .into(),
                )
                .into(),
            }
            .into(),
            argument: Term::Error.into(),
        };

        let mut machine = Machine::new(
            Language::PlutusV3,
            CostModel::default(),
            ExBudget::default(),
            200,
        );

        assert!(matches!(machine.run(term), Err(Error::EvaluationFailure)));
        assert!(machine.frames.is_empty());
    }

    #[test]
    fn nested_constr_and_case_and_list_spines() {
        // Constr fields and case branches are entered in place, closures
        // escape from inside them, and list spines are consed onto, shared
        // and split. Small enough to run under miri.
        let eval = |src: &str| {
            let program: Program<NamedDeBruijn> =
                crate::parser::program(src).unwrap().try_into().unwrap();

            program.eval(ExBudget::max()).result().unwrap()
        };

        let int = |i: i32| Term::Constant(Constant::Integer(i.into()).into());

        assert_eq!(
            eval(
                "(program 1.1.0
                  [ (lam f
                      (case (constr 1 (con integer 7) f)
                        (lam a (lam g (con integer 0)))
                        (lam a (lam g
                          [ g (constr 0 a (case (constr 0) (con integer 2))) ]))))
                    (lam p (case p (lam x (lam y [(builtin addInteger) x y])))) ])"
            ),
            int(9)
        );

        assert_eq!(
            eval(
                "(program 1.1.0
                  [ (lam cons
                      [ (lam l
                          [ (lam a
                              [ (lam b
                                  [ [ (builtin addInteger)
                                      [ (force (builtin headList))
                                        [ (force (builtin tailList)) b ] ] ]
                                    [ (force (builtin headList))
                                      [ [ (force (builtin dropList)) (con integer 2) ] a ] ] ])
                                [ [ cons (con integer 30) ] l ] ])
                            [ [ cons (con integer 20) ] [ [ cons (con integer 10) ] l ] ] ])
                        (con (list integer) [1, 2]) ])
                    (force (builtin mkCons)) ])"
            ),
            int(2)
        );
    }

    /// Evaluates a textual program at a protocol version, with the default
    /// cost model.
    fn eval_at(language: Language, protocol_major_version: u16, source: &str) -> EvalResult {
        let program = crate::parser::program(source).unwrap();

        Program::<NamedDeBruijn>::try_from(program)
            .unwrap()
            .eval_version_with_protocol(ExBudget::default(), &language, protocol_major_version)
    }

    fn program(
        version: (usize, usize, usize),
        term: Term<NamedDeBruijn>,
    ) -> Program<NamedDeBruijn> {
        Program { version, term }
    }

    // The expected outcomes below are the Haskell evaluator's
    // (`deserialiseScript` -> `evaluateTerm`) at plutus 1b03c165.

    #[test]
    fn case_on_builtin_types_from_van_rossem() {
        let source = "(program 1.1.0 (case (con bool True) (con integer 0) (con integer 1)))";

        assert!(matches!(
            eval_at(Language::PlutusV3, PLOMIN_PROTOCOL_VERSION, source).result(),
            Err(Error::NonConstrScrutinized(_))
        ));

        for language in [Language::PlutusV1, Language::PlutusV3] {
            let result = eval_at(language, VAN_ROSSEM_PROTOCOL_VERSION, source);

            assert_eq!(result.result().unwrap(), Term::integer(1.into()));
            assert_eq!(
                result.cost(),
                ExBudget {
                    mem: 400,
                    cpu: 48100
                }
            );
        }
    }

    #[test]
    fn case_on_data_from_dijkstra_and_uplc_1_2() {
        let case = |version: &str, scrutinee: &str, branches: &str| {
            format!("(program {version} (case (con data {scrutinee}) {branches}))")
        };
        let source = case(
            "1.2.0",
            "(Constr 1 [I 5])",
            "(lam x (con integer 0)) (lam x x)",
        );

        for language in [Language::PlutusV1, Language::PlutusV3] {
            let result = eval_at(language, DIJKSTRA_PROTOCOL_VERSION, &source);

            assert_eq!(
                result.result().unwrap(),
                Term::Constant(
                    Constant::ProtoList(
                        Type::Data,
                        vec![Constant::Data(Data::integer(5.into())).into()].into(),
                    )
                    .into()
                )
            );
            assert_eq!(
                result.cost(),
                ExBudget {
                    mem: 500,
                    cpu: 64100
                }
            );
        }

        for (protocol_major_version, source) in [
            // Before Dijkstra, or before UPLC 1.2.0, Data is not a scrutinee.
            (VAN_ROSSEM_PROTOCOL_VERSION, source.clone()),
            (DIJKSTRA_PROTOCOL_VERSION, source.replace("1.2.0", "1.1.0")),
            // A constructor without a branch, and Data other than a constructor.
            (
                DIJKSTRA_PROTOCOL_VERSION,
                case("1.2.0", "(Constr 2 [])", "(lam x x) (lam x x)"),
            ),
            (
                DIJKSTRA_PROTOCOL_VERSION,
                case("1.2.0", "(I 0)", "(lam x x)"),
            ),
        ] {
            let result = eval_at(Language::PlutusV3, protocol_major_version, &source);

            assert!(
                result.result().is_err(),
                "{source} at {protocol_major_version}"
            );
            assert_eq!(result.cost(), ExBudget { mem: 100, cpu: 100 });
        }
    }

    #[test]
    fn constr_fields_limited_as_the_ledger_does() {
        let constr =
            |fields: usize| program((1, 1, 0), Term::constr(0, vec![Term::unit(); fields]));

        let result =
            constr(MAX_CONSTR_FIELDS).eval_version(ExBudget::default(), &Language::PlutusV3);
        assert!(result.result().is_ok());
        assert_eq!(
            result.cost(),
            ExBudget {
                mem: 102600,
                cpu: 16400100
            }
        );

        // Rejected wherever it is, as the ledger refuses to decode it.
        let latent = program(
            (1, 1, 0),
            Term::Delay(Term::constr(0, vec![Term::unit(); MAX_CONSTR_FIELDS + 1]).into()),
        );
        for program in [constr(MAX_CONSTR_FIELDS + 1), latent] {
            assert_eq!(
                program
                    .eval_version(ExBudget::default(), &Language::PlutusV3)
                    .result(),
                Err(Error::ConstrTooManyFields(MAX_CONSTR_FIELDS + 1))
            );
        }
    }

    #[test]
    fn output_lengths_beyond_the_signed_64_bit_range_rejected() {
        // Sizes from 2^63 used to wrap to a negative length that passed the
        // maximum, and then failed to allocate given a budget large enough
        // for their cost.
        for size in ["9223372036854775808", "18446744073709551615"] {
            for source in [
                format!(
                    "[(builtin integerToByteString) (con bool True) (con integer {size}) (con integer 0)]"
                ),
                format!("[(builtin replicateByte) (con integer {size}) (con integer 0)]"),
            ] {
                let program: Program<NamedDeBruijn> =
                    crate::parser::program(&format!("(program 1.1.0 {source})"))
                        .unwrap()
                        .try_into()
                        .unwrap();

                let budget = ExBudget {
                    mem: i64::MAX,
                    cpu: i64::MAX,
                };

                assert!(program.eval(budget).result().is_err(), "{source}");
            }
        }
    }

    #[test]
    fn constant_types_limited_as_the_ledger_does() {
        let lists = |depth: usize, element: &str| {
            (0..depth).fold(element.to_string(), |t, _| format!("(list {t})"))
        };

        // A list type takes 2 more tags than its element type, and a pair type
        // 3 more than its two; the ledger allows 32.
        for (r#type, value, fits) in [
            (lists(15, "integer"), "[]".to_string(), true),
            (lists(16, "integer"), "[]".to_string(), false),
            (
                format!("(pair {} unit)", lists(13, "integer")),
                "([], ())".to_string(),
                true,
            ),
            (
                format!("(pair {} (list unit))", lists(13, "integer")),
                "([], [])".to_string(),
                false,
            ),
        ] {
            let source = format!("(program 1.1.0 (con {type} {value}))");
            let result = eval_at(Language::PlutusV3, VAN_ROSSEM_PROTOCOL_VERSION, &source);

            if fits {
                assert!(result.result().is_ok(), "{type}");
            } else {
                assert!(
                    matches!(result.result(), Err(Error::ConstantTypeTooLarge(_))),
                    "{type}"
                );
            }
        }
    }

    #[test]
    fn languages_unavailable_before_they_are_introduced() {
        for language in [Language::PlutusV1, Language::PlutusV2, Language::PlutusV3] {
            let introduced_in = language_introduced_in(&language);
            let source = "(program 1.0.0 (con unit ()))";

            assert_eq!(
                eval_at(language.clone(), introduced_in - 1, source).result(),
                Err(Error::LanguageNotAvailable(language.clone()))
            );
            assert!(eval_at(language, introduced_in, source).result().is_ok());
        }
    }

    fn var(index: usize) -> Term<NamedDeBruijn> {
        Term::Var(
            NamedDeBruijn {
                text: "x".to_string(),
                index: index.into(),
            }
            .into(),
        )
    }

    fn lambda(body: Term<NamedDeBruijn>) -> Term<NamedDeBruijn> {
        Term::Lambda {
            parameter_name: NamedDeBruijn {
                text: "x".to_string(),
                index: 0.into(),
            }
            .into(),
            body: body.into(),
        }
    }

    #[test]
    #[cfg_attr(
        target_family = "wasm",
        ignore = "spawns a thread with a bounded stack"
    )]
    fn evaluates_deep_terms_in_bounded_stack() {
        #[cfg(not(miri))]
        const DEPTH: usize = 100_000;
        #[cfg(miri)]
        const DEPTH: usize = 500;

        let nest = |leaf: Term<NamedDeBruijn>,
                    f: fn(Term<NamedDeBruijn>) -> Term<NamedDeBruijn>| {
            (0..DEPTH).fold(leaf, |term, _| f(term))
        };

        // Far too little to evaluate or discharge the nesting recursively.
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let evaluate = |term: Term<NamedDeBruijn>| {
                    Program {
                        version: (1, 1, 0),
                        term,
                    }
                    .eval_version(ExBudget::max(), &Language::PlutusV3)
                    .result()
                };

                // Values discharged back into the terms they came from.
                let delays = nest(Term::Error, |term| term.delay());
                assert_eq!(evaluate(delays.clone()), Ok(delays));

                let lambdas = nest(var(1), lambda);
                assert_eq!(evaluate(lambdas.clone()), Ok(lambdas));

                let constrs = nest(Term::unit(), |term| Term::Constr {
                    tag: 0,
                    fields: vec![term],
                });
                assert_eq!(evaluate(constrs.clone()), Ok(constrs));

                // Values discharged with the values their environments bind:
                // the outermost `x` is the unit the lambda around it is applied
                // to, while the others are bound inside the value.
                let closure = |term| lambda(term).apply(var(1)).delay();
                let closures = (1..DEPTH).fold(var(1), |term, _| closure(term));
                assert_eq!(
                    evaluate(lambda(closure(closures.clone())).apply(Term::unit())),
                    Ok(lambda(closures).apply(Term::unit()).delay())
                );

                // Deep stacks of frames.
                let forces = nest(Term::unit(), |term| term.delay().force());
                assert_eq!(evaluate(forces), Ok(Term::unit()));

                let arguments = nest(Term::unit(), |term| lambda(var(1)).apply(term));
                assert_eq!(evaluate(arguments), Ok(Term::unit()));

                let functions = (0..DEPTH).fold(nest(Term::unit(), lambda), |term, _| {
                    term.apply(Term::Error.delay())
                });
                assert_eq!(evaluate(functions), Ok(Term::unit()));

                let scrutinees = nest(
                    Term::Constr {
                        tag: 0,
                        fields: vec![],
                    },
                    |term| Term::Case {
                        constr: term.into(),
                        branches: vec![Term::Constr {
                            tag: 0,
                            fields: vec![],
                        }],
                    },
                );
                assert_eq!(
                    evaluate(scrutinees),
                    Ok(Term::Constr {
                        tag: 0,
                        fields: vec![]
                    })
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    #[cfg_attr(
        target_family = "wasm",
        ignore = "spawns a thread with a bounded stack"
    )]
    fn formats_errors_holding_deep_data_in_bounded_stack() {
        #[cfg(not(miri))]
        const DEPTH: usize = 100_000;
        #[cfg(miri)]
        const DEPTH: usize = 500;

        // Far too little to format the nesting recursively.
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let data =
                    (0..DEPTH).fold(Data::integer(0.into()), |data, _| Data::list(vec![data]));

                for builtin in [
                    DefaultFunction::UnConstrData,
                    DefaultFunction::UnMapData,
                    DefaultFunction::UnIData,
                    DefaultFunction::UnBData,
                ] {
                    let program = Program {
                        version: (1, 1, 0),
                        term: Term::<NamedDeBruijn>::Builtin(builtin)
                            .apply(Term::Constant(Constant::Data(data.clone()).into())),
                    };

                    let result = program.eval_version(ExBudget::max(), &Language::PlutusV3);
                    let error = result.error().unwrap();

                    assert!(matches!(error, Error::DeserialisationError(..)));
                    assert!(format!("{error}").len() < 1 << 16);
                    assert!(format!("{error:?}").len() < 1 << 16);
                    assert!(format!("{error:#?}").len() < 1 << 20);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn results_are_only_discharged_on_demand() {
        // Each application of `double` returns a constr whose two fields share
        // the value it got, so the value is evaluated in 64 steps and in a
        // little memory, but discharges into a term with 2^64 constrs.
        let double = lambda(Term::Constr {
            tag: 0,
            fields: vec![var(1), var(1)],
        });

        let program = Program {
            version: (1, 1, 0),
            term: lambda((0..64).fold(Term::unit(), |term, _| var(1).apply(term))).apply(double),
        };

        let result = program.eval_version(ExBudget::default(), &Language::PlutusV3);

        assert!(!result.failed(false, &Language::PlutusV2));
        assert!(result.failed(true, &Language::PlutusV3));
        assert_eq!(result.error(), None);
        assert_eq!(result.constant(), None);
        assert!(format!("{result:?}").len() < 1 << 20);
    }

    #[test]
    fn checked_program_matches_unchecked_evaluation_with_applied_data() {
        let program = Program {
            version: (1, 1, 0),
            term: lambda(lambda(Term::unit())),
        };
        let checked = CheckedProgram::new(
            program.clone(),
            Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
        )
        .unwrap();

        let arg1 = Data::integer(42.into());
        let arg2 = Data::list(vec![Data::bytestring(vec![1, 2, 3])]);

        let unchecked_applied = program.apply_data(arg1.clone()).apply_data(arg2.clone());
        let checked_applied = checked.apply_data(arg1).apply_data(arg2);

        let costs = Arc::new(CostModel::default_for_language_and_protocol(
            &Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
        ));
        let budget = ExBudget::default();

        let mut m1 = Machine::new_with_protocol(
            Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
            (*costs).clone(),
            budget,
            200,
        );
        let r1 = m1.run_program(unchecked_applied);

        let mut m2 = Machine::new_with_shared_costs(
            Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
            Arc::clone(&costs),
            budget,
            200,
        );
        let r2 = m2.run_checked_program(checked_applied.clone());

        assert_eq!(r1, r2);
        assert_eq!(m1.ex_budget, m2.ex_budget);
        assert_eq!(
            m1.traces
                .into_iter()
                .filter_map(Trace::unwrap_log)
                .collect::<Vec<_>>(),
            m2.traces
                .into_iter()
                .filter_map(Trace::unwrap_log)
                .collect::<Vec<_>>()
        );

        let mut m3 = Machine::new_with_shared_costs(
            Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
            costs,
            budget,
            200,
        );
        let v3 = m3.evaluate_checked_program(checked_applied).unwrap();
        assert!(matches!(
            v3,
            super::Value::Con(ref c) if matches!(c.as_ref(), Constant::Unit)
        ));
        assert_eq!(m1.ex_budget, m3.ex_budget);
    }

    #[test]
    fn checked_program_rejects_invalid_programs_and_rechecks_on_protocol_mismatch() {
        // Open term is rejected.
        let open = Program {
            version: (1, 1, 0),
            term: var(1),
        };
        assert!(matches!(
            CheckedProgram::new(open, Language::PlutusV3, VAN_ROSSEM_PROTOCOL_VERSION),
            Err(Error::OpenTermEvaluated(_))
        ));

        // Language unavailable before its introduction protocol version.
        let unit = Program {
            version: (1, 1, 0),
            term: Term::unit(),
        };
        assert!(matches!(
            CheckedProgram::new(unit, Language::PlutusV3, 8),
            Err(Error::LanguageNotAvailable(Language::PlutusV3))
        ));

        // Constr with more than MAX_CONSTR_FIELDS fields is rejected.
        let too_many_fields = Program {
            version: (1, 1, 0),
            term: Term::Constr {
                tag: 0,
                fields: vec![Term::unit(); MAX_CONSTR_FIELDS + 1],
            },
        };
        assert!(matches!(
            CheckedProgram::new(
                too_many_fields,
                Language::PlutusV3,
                VAN_ROSSEM_PROTOCOL_VERSION
            ),
            Err(Error::ConstrTooManyFields(_))
        ));

        // Program with a PV11 builtin passes CheckedProgram::new at PV11,
        // and is still rejected if run on a PV10 machine (fail-safe fallback).
        let pv11_builtin = Program {
            version: (1, 1, 0),
            term: Term::Delay(Rc::new(Term::Builtin(DefaultFunction::DropList))),
        };
        let checked_pv11 = CheckedProgram::new(
            pv11_builtin,
            Language::PlutusV3,
            VAN_ROSSEM_PROTOCOL_VERSION,
        )
        .unwrap();

        let mut pv10_machine = Machine::new_with_protocol(
            Language::PlutusV3,
            10,
            CostModel::default_for_language_and_protocol(&Language::PlutusV3, 10),
            ExBudget::default(),
            200,
        );
        assert!(matches!(
            pv10_machine.run_checked_program(checked_pv11),
            Err(Error::BuiltinNotAvailable(DefaultFunction::DropList))
        ));
    }
}
