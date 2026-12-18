// Bob-Pipe: a Sculta-Pipe compatible declarative language, plus scene
// commands for lights, cameras, world shading and rendering.

use crate::csg::*;
use crate::math::*;
use crate::mesh::*;
use crate::ops;

// ------------------------------------------------------------------ lexer

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Num(f64),
    Str(String),
    Id(String),
    Sym(String),
    Nl,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub t: Tok,
    pub line: usize,
}

fn is_id_start(c: u8) -> bool {
    (c >= b'a' && c <= b'z') || (c >= b'A' && c <= b'Z') || c == b'_'
}
fn is_digit(c: u8) -> bool {
    c >= b'0' && c <= b'9'
}

pub fn lex(src: &str) -> Result<Vec<Token>, String> {
    let b = src.as_bytes();
    let mut out: Vec<Token> = Vec::new();
    let mut i = 0;
    let mut line = 1;
    let mut depth: i64 = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'\n' {
            if depth <= 0 {
                out.push(Token { t: Tok::Nl, line });
            }
            line += 1;
            i += 1;
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' || c == b';' {
            if c == b';' && depth <= 0 {
                out.push(Token { t: Tok::Nl, line });
            }
            i += 1;
            continue;
        }
        if is_digit(c) || (c == b'.' && i + 1 < b.len() && is_digit(b[i + 1])) {
            let s = i;
            while i < b.len() && (is_digit(b[i]) || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let save = i;
                i += 1;
                if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
                    i += 1;
                }
                if i < b.len() && is_digit(b[i]) {
                    while i < b.len() && is_digit(b[i]) {
                        i += 1;
                    }
                } else {
                    i = save;
                }
            }
            let text = &src[s..i];
            let v = parse_num(text).ok_or(format!("line {}: bad number '{}'", line, text))?;
            out.push(Token { t: Tok::Num(v), line });
            continue;
        }
        if is_id_start(c) {
            let s = i;
            while i < b.len() && (is_id_start(b[i]) || is_digit(b[i])) {
                i += 1;
            }
            out.push(Token { t: Tok::Id(String::from(&src[s..i])), line });
            continue;
        }
        if c == b'"' || c == b'\'' {
            let q = c;
            i += 1;
            let s = i;
            while i < b.len() && b[i] != q {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if i >= b.len() {
                return Err(format!("line {}: unterminated string", line));
            }
            out.push(Token { t: Tok::Str(String::from(&src[s..i])), line });
            i += 1;
            continue;
        }
        let two = if i + 1 < b.len() { &src[i..i + 2] } else { "" };
        if two == "//" || two == "**" || two == "==" || two == "!=" || two == "<=" || two == ">=" {
            out.push(Token { t: Tok::Sym(String::from(two)), line });
            i += 2;
            continue;
        }
        if c == b'(' || c == b'[' || c == b'{' {
            depth += 1;
        }
        if c == b')' || c == b']' || c == b'}' {
            depth -= 1;
        }
        let one = &src[i..i + 1];
        if "+-*/%()[]{},=|:<>.".contains(one) {
            out.push(Token { t: Tok::Sym(String::from(one)), line });
            i += 1;
            continue;
        }
        return Err(format!("line {}: unexpected character '{}'", line, one));
    }
    out.push(Token { t: Tok::Nl, line });
    out.push(Token { t: Tok::Eof, line });
    // Join lines: a line starting with '|' continues the previous one, and so
    // does a line after one that ends with '|' or a binary operator.
    let mut joined: Vec<Token> = Vec::with_capacity(out.len());
    let mut k = 0;
    while k < out.len() {
        let t = out[k].clone();
        if t.t == Tok::Nl {
            let mut j = k;
            while j < out.len() && out[j].t == Tok::Nl {
                j += 1;
            }
            let next_pipe = j < out.len() && out[j].t == Tok::Sym(String::from("|"));
            let prev_cont = match joined.last() {
                Some(p) => match &p.t {
                    Tok::Sym(s) => s == "|" || s == "+" || s == "-" || s == "*" || s == "/" || s == "=",
                    _ => false,
                },
                None => true,
            };
            if next_pipe || prev_cont {
                k = j;
                continue;
            }
            joined.push(t);
            k = j;
            continue;
        }
        joined.push(t);
        k += 1;
    }
    Ok(joined)
}

fn parse_num(s: &str) -> Option<f64> {
    s.parse::<f64>().ok()
}

// ------------------------------------------------------------------ parser

#[derive(Clone, Debug)]
pub enum Expr {
    Num(f64),
    Str(String),
    Name(String),
    List(Vec<Expr>),
    Comp(Box<Expr>, Vec<String>, Box<Expr>, Option<Box<Expr>>),
    Bin(String, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Call(String, Vec<Expr>, Vec<(String, Expr)>),
    Index(Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign(String, Expr, usize),
    Def(String, Vec<(String, Option<Expr>)>, Expr),
    Expr(Expr, usize),
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].t
    }
    fn peek_at(&self, k: usize) -> &Tok {
        let i = if self.pos + k < self.toks.len() { self.pos + k } else { self.toks.len() - 1 };
        &self.toks[i].t
    }
    fn line(&self) -> usize {
        self.toks[self.pos].line
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos].t.clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn is_sym(&self, s: &str) -> bool {
        match self.peek() {
            Tok::Sym(x) => x == s,
            _ => false,
        }
    }
    fn is_id(&self, s: &str) -> bool {
        match self.peek() {
            Tok::Id(x) => x == s,
            _ => false,
        }
    }
    fn expect(&mut self, s: &str) -> Result<(), String> {
        if self.is_sym(s) {
            self.next();
            Ok(())
        } else {
            Err(format!("line {}: expected '{}', found {:?}", self.line(), s, self.peek()))
        }
    }

    fn program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        loop {
            while *self.peek() == Tok::Nl {
                self.next();
            }
            if *self.peek() == Tok::Eof {
                break;
            }
            out.push(self.stmt()?);
            match self.peek() {
                Tok::Nl | Tok::Eof => {}
                t => return Err(format!("line {}: unexpected {:?}", self.line(), t)),
            }
        }
        Ok(out)
    }

    fn stmt(&mut self) -> Result<Stmt, String> {
        let line = self.line();
        if self.is_id("def") {
            self.next();
            let name = match self.next() {
                Tok::Id(s) => s,
                t => return Err(format!("line {}: expected a name after def, found {:?}", line, t)),
            };
            self.expect("(")?;
            let mut params = Vec::new();
            while !self.is_sym(")") {
                let p = match self.next() {
                    Tok::Id(s) => s,
                    t => return Err(format!("line {}: bad parameter {:?}", line, t)),
                };
                let mut dflt = None;
                if self.is_sym("=") {
                    self.next();
                    dflt = Some(self.expr()?);
                }
                params.push((p, dflt));
                if self.is_sym(",") {
                    self.next();
                }
            }
            self.expect(")")?;
            if self.is_sym(":") {
                self.next();
            } else {
                self.expect("=")?;
            }
            let body = self.expr()?;
            return Ok(Stmt::Def(name, params, body));
        }
        if let Tok::Id(name) = self.peek().clone() {
            if *self.peek_at(1) == Tok::Sym(String::from("=")) {
                self.next();
                self.next();
                let e = self.expr()?;
                return Ok(Stmt::Assign(name, e, line));
            }
        }
        let e = self.expr()?;
        Ok(Stmt::Expr(e, line))
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.cond()?;
        while self.is_sym("|") {
            self.next();
            let name = match self.next() {
                Tok::Id(s) => s,
                t => return Err(format!("line {}: expected an operation after '|', found {:?}", self.line(), t)),
            };
            let mut args = vec![lhs];
            let mut kwargs = Vec::new();
            if self.is_sym("(") {
                self.call_args(&mut args, &mut kwargs)?;
            }
            lhs = Expr::Call(name, args, kwargs);
        }
        Ok(lhs)
    }

    fn cond(&mut self) -> Result<Expr, String> {
        let a = self.or_expr()?;
        if self.is_id("if") {
            self.next();
            let c = self.or_expr()?;
            if !self.is_id("else") {
                return Err(format!("line {}: expected else", self.line()));
            }
            self.next();
            let b = self.cond()?;
            return Ok(Expr::Cond(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(a)
    }

    fn or_expr(&mut self) -> Result<Expr, String> {
        let mut a = self.and_expr()?;
        while self.is_id("or") {
            self.next();
            let b = self.and_expr()?;
            a = Expr::Bin(String::from("or"), Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn and_expr(&mut self) -> Result<Expr, String> {
        let mut a = self.not_expr()?;
        while self.is_id("and") {
            self.next();
            let b = self.not_expr()?;
            a = Expr::Bin(String::from("and"), Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn not_expr(&mut self) -> Result<Expr, String> {
        if self.is_id("not") {
            self.next();
            let a = self.not_expr()?;
            return Ok(Expr::Not(Box::new(a)));
        }
        self.cmp()
    }

    fn cmp(&mut self) -> Result<Expr, String> {
        let a = self.sum()?;
        for op in ["==", "!=", "<=", ">=", "<", ">"] {
            if self.is_sym(op) {
                self.next();
                let b = self.sum()?;
                return Ok(Expr::Bin(String::from(op), Box::new(a), Box::new(b)));
            }
        }
        Ok(a)
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut a = self.term()?;
        loop {
            if self.is_sym("+") || self.is_sym("-") {
                let op = match self.next() {
                    Tok::Sym(s) => s,
                    _ => String::new(),
                };
                let b = self.term()?;
                a = Expr::Bin(op, Box::new(a), Box::new(b));
            } else {
                break;
            }
        }
        Ok(a)
    }

    fn term(&mut self) -> Result<Expr, String> {
        let mut a = self.unary()?;
        loop {
            if self.is_sym("*") || self.is_sym("/") || self.is_sym("//") || self.is_sym("%") {
                let op = match self.next() {
                    Tok::Sym(s) => s,
                    _ => String::new(),
                };
                let b = self.unary()?;
                a = Expr::Bin(op, Box::new(a), Box::new(b));
            } else {
                break;
            }
        }
        Ok(a)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        if self.is_sym("-") {
            self.next();
            let a = self.unary()?;
            return Ok(Expr::Neg(Box::new(a)));
        }
        if self.is_sym("+") {
            self.next();
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Result<Expr, String> {
        let a = self.postfix()?;
        if self.is_sym("**") {
            self.next();
            let b = self.unary()?;
            return Ok(Expr::Bin(String::from("**"), Box::new(a), Box::new(b)));
        }
        Ok(a)
    }

    fn postfix(&mut self) -> Result<Expr, String> {
        let mut a = self.atom()?;
        while self.is_sym("[") {
            self.next();
            let i = self.expr()?;
            self.expect("]")?;
            a = Expr::Index(Box::new(a), Box::new(i));
        }
        Ok(a)
    }

    fn call_args(&mut self, args: &mut Vec<Expr>, kwargs: &mut Vec<(String, Expr)>) -> Result<(), String> {
        self.expect("(")?;
        while !self.is_sym(")") {
            if let Tok::Id(k) = self.peek().clone() {
                if *self.peek_at(1) == Tok::Sym(String::from("=")) {
                    self.next();
                    self.next();
                    let v = self.expr()?;
                    kwargs.push((k, v));
                    if self.is_sym(",") {
                        self.next();
                    }
                    continue;
                }
            }
            args.push(self.expr()?);
            if self.is_sym(",") {
                self.next();
            } else if !self.is_sym(")") {
                return Err(format!("line {}: expected ',' or ')' in call, found {:?}", self.line(), self.peek()));
            }
        }
        self.expect(")")?;
        Ok(())
    }

    fn atom(&mut self) -> Result<Expr, String> {
        let line = self.line();
        match self.next() {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::Id(name) => {
                if self.is_sym("(") {
                    let mut args = Vec::new();
                    let mut kwargs = Vec::new();
                    self.call_args(&mut args, &mut kwargs)?;
                    Ok(Expr::Call(name, args, kwargs))
                } else {
                    Ok(Expr::Name(name))
                }
            }
            Tok::Sym(s) => {
                if s == "(" {
                    if self.is_sym(")") {
                        self.next();
                        return Ok(Expr::List(Vec::new()));
                    }
                    let first = self.expr()?;
                    if self.is_sym(")") {
                        self.next();
                        return Ok(first);
                    }
                    let mut items = vec![first];
                    while self.is_sym(",") {
                        self.next();
                        if self.is_sym(")") {
                            break;
                        }
                        items.push(self.expr()?);
                    }
                    self.expect(")")?;
                    Ok(Expr::List(items))
                } else if s == "[" {
                    if self.is_sym("]") {
                        self.next();
                        return Ok(Expr::List(Vec::new()));
                    }
                    let first = self.expr()?;
                    if self.is_id("for") {
                        self.next();
                        let mut vars = Vec::new();
                        let paren = self.is_sym("(");
                        if paren {
                            self.next();
                        }
                        loop {
                            match self.next() {
                                Tok::Id(v) => vars.push(v),
                                t => return Err(format!("line {}: bad loop variable {:?}", line, t)),
                            }
                            if self.is_sym(",") {
                                self.next();
                            } else {
                                break;
                            }
                        }
                        if paren {
                            self.expect(")")?;
                        }
                        if !self.is_id("in") {
                            return Err(format!("line {}: expected 'in'", line));
                        }
                        self.next();
                        let iter = self.or_expr()?;
                        let mut filt = None;
                        if self.is_id("if") {
                            self.next();
                            filt = Some(Box::new(self.or_expr()?));
                        }
                        self.expect("]")?;
                        return Ok(Expr::Comp(Box::new(first), vars, Box::new(iter), filt));
                    }
                    let mut items = vec![first];
                    while self.is_sym(",") {
                        self.next();
                        if self.is_sym("]") {
                            break;
                        }
                        items.push(self.expr()?);
                    }
                    self.expect("]")?;
                    Ok(Expr::List(items))
                } else {
                    Err(format!("line {}: unexpected '{}'", line, s))
                }
            }
            t => Err(format!("line {}: unexpected {:?}", line, t)),
        }
    }
}

pub fn parse(src: &str) -> Result<Vec<Stmt>, String> {
    let toks = lex(src)?;
    let mut p = Parser { toks, pos: 0 };
    p.program()
}

// ------------------------------------------------------------------ values

#[derive(Clone, Debug)]
pub enum Value {
    Num(f64),
    Str(String),
    List(Vec<Value>),
    Mesh(Box<Mesh>),
    Sym(String),
    None,
}

impl Value {
    fn kind(&self) -> &'static str {
        match self {
            Value::Num(_) => "number",
            Value::Str(_) => "string",
            Value::List(_) => "list",
            Value::Mesh(_) => "mesh",
            Value::Sym(_) => "name",
            Value::None => "none",
        }
    }
}

// ------------------------------------------------------------------ scene

#[derive(Clone, Debug)]
pub struct Light {
    pub kind: String, // point | sun | spot | area
    pub pos: V3,
    pub dir: V3,
    pub color: V3,
    pub power: f64,
    pub radius: f64,
    pub angle: f64,
    pub blend: f64,
    pub size: f64,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub pos: V3,
    pub target: V3,
    pub up: V3,
    pub fov: f64,
    pub aperture: f64,
    pub focus: f64,
    pub set: bool,
    pub ortho: bool,
}

#[derive(Clone, Debug)]
pub struct World {
    pub top: V3,
    pub horizon: V3,
    pub bottom: V3,
    pub strength: f64,
    /// True until world()/sky() is called: the default sky gets a studio rig.
    pub sky: bool,
    pub sun_dir: V3,
    pub sun_color: V3,
    pub sun_strength: f64,
    pub sun_size: f64,
    pub fog: f64,
    pub fog_color: V3,
}

#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub width: usize,
    pub height: usize,
    pub spp: usize,
    pub bounces: usize,
    pub denoise: bool,
    pub exposure: f64,
    pub ground: bool,
    pub ground_mat: Material,
    pub view: String,
    pub tonemap: String,
    pub threads: usize,
    pub studio: bool,
    pub seed: u64,
    /// Clamp for indirect light contributions (0 = off).
    pub clamp: f64,
}

pub struct Scene {
    pub parts: Vec<(String, Mesh)>,
    pub last: String,
    pub lights: Vec<Light>,
    pub camera: Camera,
    pub world: World,
    pub render: RenderSettings,
    pub units: String,
    pub log: Vec<String>,
    pub default_smooth: f64,
}

impl Scene {
    pub fn new() -> Scene {
        let mut gm = Material::default_mat();
        gm.name = String::from("ground");
        gm.color = v3(0.6, 0.6, 0.62);
        gm.roughness = 0.6;
        Scene {
            parts: Vec::new(),
            last: String::new(),
            lights: Vec::new(),
            camera: Camera {
                pos: v3(4.0, -6.0, 4.0),
                target: V3::zero(),
                up: v3(0.0, 0.0, 1.0),
                fov: 40.0,
                aperture: 0.0,
                focus: 0.0,
                set: false,
                ortho: false,
            },
            world: World {
                top: v3(0.35, 0.5, 0.85),
                horizon: v3(0.85, 0.88, 0.95),
                bottom: v3(0.25, 0.23, 0.22),
                strength: 1.0,
                sky: true,
                sun_dir: v3(0.4, -0.5, 0.75).norm(),
                sun_color: v3(1.0, 0.95, 0.88),
                sun_strength: 0.0,
                sun_size: 2.0,
                fog: 0.0,
                fog_color: v3(0.8, 0.85, 0.9),
            },
            render: RenderSettings {
                width: 640,
                height: 480,
                spp: 32,
                bounces: 6,
                denoise: true,
                exposure: 0.0,
                ground: true,
                ground_mat: gm,
                view: String::from("iso"),
                tonemap: String::from("aces"),
                threads: 0,
                studio: false,
                seed: 1,
                clamp: 10.0,
            },
            units: String::from("m"),
            log: Vec::new(),
            default_smooth: 0.0,
        }
    }

    pub fn part(&self, name: &str) -> Option<&Mesh> {
        for (n, m) in &self.parts {
            if n == name {
                return Some(m);
            }
        }
        None
    }

    fn set_part(&mut self, name: &str, m: Mesh) {
        let mut i = 0;
        while i < self.parts.len() {
            if self.parts[i].0 == name {
                self.parts[i].1 = m;
                self.last = String::from(name);
                return;
            }
            i += 1;
        }
        self.parts.push((String::from(name), m));
        self.last = String::from(name);
    }

    pub fn del_part(&mut self, name: &str) {
        let mut i = 0;
        while i < self.parts.len() {
            if self.parts[i].0 == name {
                self.parts.remove(i);
                return;
            }
            i += 1;
        }
    }
}

// ------------------------------------------------------------------ evaluator

struct Func {
    name: String,
    params: Vec<(String, Option<Expr>)>,
    body: Expr,
}

pub struct Interp {
    pub scene: Scene,
    vars: Vec<(String, Value)>,
    funcs: Vec<Func>,
    depth: usize,
}

struct Args {
    pos: Vec<Value>,
    kw: Vec<(String, Value)>,
    fname: String,
}

impl Args {
    fn get(&self, i: usize, name: &str) -> Option<&Value> {
        for (k, v) in &self.kw {
            if k == name {
                return Some(v);
            }
        }
        if i < self.pos.len() {
            Some(&self.pos[i])
        } else {
            None
        }
    }
    fn kw(&self, name: &str) -> Option<&Value> {
        for (k, v) in &self.kw {
            if k == name {
                return Some(v);
            }
        }
        None
    }
    fn num(&self, i: usize, name: &str, dflt: f64) -> Result<f64, String> {
        match self.get(i, name) {
            None => Ok(dflt),
            Some(Value::Num(v)) => Ok(*v),
            Some(Value::Sym(s)) if s == "true" || s == "True" => Ok(1.0),
            Some(Value::Sym(s)) if s == "false" || s == "False" => Ok(0.0),
            Some(v) => Err(format!("{}: argument '{}' must be a number, got a {}", self.fname, name, v.kind())),
        }
    }
    fn req(&self, i: usize, name: &str) -> Result<f64, String> {
        match self.get(i, name) {
            None => Err(format!("{}: missing argument '{}'", self.fname, name)),
            Some(Value::Num(v)) => Ok(*v),
            Some(v) => Err(format!("{}: argument '{}' must be a number, got a {}", self.fname, name, v.kind())),
        }
    }
    fn vec3(&self, i: usize, name: &str, dflt: V3) -> Result<V3, String> {
        match self.get(i, name) {
            None => Ok(dflt),
            Some(v) => to_v3(v).ok_or(format!("{}: argument '{}' must be (x, y, z)", self.fname, name)),
        }
    }
    fn word(&self, i: usize, name: &str, dflt: &str) -> String {
        match self.get(i, name) {
            Some(Value::Str(s)) => s.clone(),
            Some(Value::Sym(s)) => s.clone(),
            _ => String::from(dflt),
        }
    }
    fn boolean(&self, i: usize, name: &str, dflt: bool) -> bool {
        match self.get(i, name) {
            Some(Value::Num(v)) => *v != 0.0,
            Some(Value::Sym(s)) => s == "true" || s == "True",
            _ => dflt,
        }
    }
    fn mesh(&self, i: usize, name: &str) -> Result<Mesh, String> {
        match self.get(i, name) {
            Some(v) => to_mesh(v).ok_or(format!("{}: argument '{}' must be a mesh", self.fname, name)),
            None => Err(format!("{}: missing mesh argument '{}'", self.fname, name)),
        }
    }
}

fn to_v3(v: &Value) -> Option<V3> {
    match v {
        Value::List(xs) => {
            if xs.len() < 2 || xs.len() > 4 {
                return None;
            }
            let mut a = [0.0f64; 3];
            let mut i = 0;
            while i < xs.len() && i < 3 {
                match &xs[i] {
                    Value::Num(n) => a[i] = *n,
                    _ => return None,
                }
                i += 1;
            }
            Some(v3(a[0], a[1], a[2]))
        }
        Value::Num(n) => Some(V3::splat(*n)),
        _ => None,
    }
}

fn to_mesh(v: &Value) -> Option<Mesh> {
    match v {
        Value::Mesh(m) => Some((**m).clone()),
        Value::List(xs) => {
            let mut parts = Vec::new();
            for x in xs {
                parts.push(to_mesh(x)?);
            }
            Some(union_all(parts))
        }
        _ => None,
    }
}

fn to_pts2(v: &Value) -> Option<Vec<(f64, f64)>> {
    match v {
        Value::List(xs) => {
            let mut out = Vec::new();
            for x in xs {
                let p = to_v3(x)?;
                out.push((p.x, p.y));
            }
            Some(out)
        }
        _ => None,
    }
}

fn to_pts3(v: &Value) -> Option<Vec<V3>> {
    match v {
        Value::List(xs) => {
            let mut out = Vec::new();
            for x in xs {
                out.push(to_v3(x)?);
            }
            Some(out)
        }
        _ => None,
    }
}

/// A list of placements: either one (x, y, z) or a list of them.
fn placements(v: &Value) -> Option<Vec<V3>> {
    if let Some(p) = to_v3(v) {
        if let Value::List(xs) = v {
            let all_num = xs.iter().all(|x| matches!(x, Value::Num(_)));
            if all_num {
                return Some(vec![p]);
            }
        }
    }
    to_pts3(v)
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Num(n) => *n != 0.0,
        Value::Str(s) => !s.is_empty(),
        Value::List(l) => !l.is_empty(),
        Value::Mesh(_) => true,
        Value::Sym(s) => s != "false" && s != "False",
        Value::None => false,
    }
}

fn fmt_num(v: f64) -> String {
    if v == v.floor() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{}", v)
    }
}

pub fn axis_index(s: &str) -> usize {
    match s {
        "x" | "X" => 0,
        "y" | "Y" => 1,
        _ => 2,
    }
}

impl Interp {
    pub fn new() -> Interp {
        Interp { scene: Scene::new(), vars: Vec::new(), funcs: Vec::new(), depth: 0 }
    }

    fn lookup(&self, name: &str) -> Option<Value> {
        let mut i = self.vars.len();
        while i > 0 {
            i -= 1;
            if self.vars[i].0 == name {
                return Some(self.vars[i].1.clone());
            }
        }
        None
    }

    fn set_var(&mut self, name: &str, v: Value) {
        let mut i = self.vars.len();
        while i > 0 {
            i -= 1;
            if self.vars[i].0 == name {
                self.vars[i].1 = v;
                return;
            }
        }
        self.vars.push((String::from(name), v));
    }

    pub fn run(&mut self, src: &str) -> Result<(), String> {
        let prog = parse(src)?;
        for st in prog {
            match st {
                Stmt::Def(name, params, body) => {
                    self.funcs.push(Func { name, params, body });
                }
                Stmt::Assign(name, e, line) => {
                    let v = self.eval(&e).map_err(|m| format!("line {}: {}", line, m))?;
                    let v = match v {
                        Value::List(ref xs) if !xs.is_empty() && xs.iter().all(|x| matches!(x, Value::Mesh(_))) => {
                            Value::Mesh(Box::new(to_mesh(&v).unwrap()))
                        }
                        other => other,
                    };
                    if let Value::Mesh(m) = &v {
                        let mut mm = (**m).clone();
                        if mm.smooth == 0.0 && self.scene.default_smooth > 0.0 {
                            mm.smooth = self.scene.default_smooth;
                        }
                        if !name.starts_with('_') {
                            self.scene.set_part(&name, mm.clone());
                        }
                        self.set_var(&name, Value::Mesh(Box::new(mm)));
                    } else {
                        self.set_var(&name, v);
                    }
                }
                Stmt::Expr(e, line) => {
                    self.eval(&e).map_err(|m| format!("line {}: {}", line, m))?;
                }
            }
        }
        Ok(())
    }

    fn eval(&mut self, e: &Expr) -> Result<Value, String> {
        match e {
            Expr::Num(v) => Ok(Value::Num(*v)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Name(n) => {
                if let Some(v) = self.lookup(n) {
                    return Ok(v);
                }
                if n == "pi" {
                    return Ok(Value::Num(PI));
                }
                if n == "true" || n == "True" {
                    return Ok(Value::Num(1.0));
                }
                if n == "false" || n == "False" {
                    return Ok(Value::Num(0.0));
                }
                // Bare words are selectors and axis names.
                Ok(Value::Sym(n.clone()))
            }
            Expr::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it)?);
                }
                Ok(Value::List(out))
            }
            Expr::Comp(elem, vars, iter, filt) => {
                let it = self.eval(iter)?;
                let xs = match it {
                    Value::List(xs) => xs,
                    v => return Err(format!("cannot iterate over a {}", v.kind())),
                };
                let mark = self.vars.len();
                let mut out = Vec::new();
                for x in xs {
                    if vars.len() == 1 {
                        self.vars.push((vars[0].clone(), x));
                    } else {
                        match x {
                            Value::List(parts) => {
                                let mut i = 0;
                                while i < vars.len() {
                                    let v = if i < parts.len() { parts[i].clone() } else { Value::None };
                                    self.vars.push((vars[i].clone(), v));
                                    i += 1;
                                }
                            }
                            _ => return Err(String::from("cannot unpack a non-list in a comprehension")),
                        }
                    }
                    let keep = match filt {
                        Some(f) => {
                            let c = self.eval(f)?;
                            truthy(&c)
                        }
                        None => true,
                    };
                    if keep {
                        let v = self.eval(elem)?;
                        out.push(v);
                    }
                    self.vars.truncate(mark);
                }
                Ok(Value::List(out))
            }
            Expr::Neg(a) => match self.eval(a)? {
                Value::Num(v) => Ok(Value::Num(-v)),
                Value::List(xs) => {
                    let mut out = Vec::new();
                    for x in xs {
                        match x {
                            Value::Num(v) => out.push(Value::Num(-v)),
                            _ => return Err(String::from("cannot negate a list of non-numbers")),
                        }
                    }
                    Ok(Value::List(out))
                }
                v => Err(format!("cannot negate a {}", v.kind())),
            },
            Expr::Not(a) => {
                let v = self.eval(a)?;
                Ok(Value::Num(if truthy(&v) { 0.0 } else { 1.0 }))
            }
            Expr::Cond(c, a, b) => {
                let cv = self.eval(c)?;
                if truthy(&cv) {
                    self.eval(a)
                } else {
                    self.eval(b)
                }
            }
            Expr::Index(a, i) => {
                let av = self.eval(a)?;
                let iv = self.eval(i)?;
                match (av, iv) {
                    (Value::List(xs), Value::Num(n)) => {
                        let mut k = n as i64;
                        if k < 0 {
                            k += xs.len() as i64;
                        }
                        if k < 0 || k as usize >= xs.len() {
                            return Err(format!("index {} out of range (length {})", n, xs.len()));
                        }
                        Ok(xs[k as usize].clone())
                    }
                    (a, _) => Err(format!("cannot index a {}", a.kind())),
                }
            }
            Expr::Bin(op, a, b) => {
                if op == "and" {
                    let av = self.eval(a)?;
                    if !truthy(&av) {
                        return Ok(av);
                    }
                    return self.eval(b);
                }
                if op == "or" {
                    let av = self.eval(a)?;
                    if truthy(&av) {
                        return Ok(av);
                    }
                    return self.eval(b);
                }
                let av = self.eval(a)?;
                let bv = self.eval(b)?;
                binop(op, av, bv)
            }
            Expr::Call(name, args, kwargs) => {
                let mut pos = Vec::with_capacity(args.len());
                for a in args {
                    pos.push(self.eval(a)?);
                }
                let mut kw = Vec::with_capacity(kwargs.len());
                for (k, v) in kwargs {
                    kw.push((k.clone(), self.eval(v)?));
                }
                self.call(name, Args { pos, kw, fname: name.clone() })
            }
        }
    }

    fn call_user(&mut self, idx: usize, a: Args) -> Result<Value, String> {
        if self.depth > 200 {
            return Err(String::from("recursion too deep"));
        }
        let params = self.funcs[idx].params.clone();
        let body = self.funcs[idx].body.clone();
        let mut bound: Vec<(String, Value)> = Vec::new();
        let mut i = 0;
        while i < params.len() {
            let (pname, dflt) = &params[i];
            let v = match a.get(i, pname) {
                Some(v) => v.clone(),
                None => match dflt {
                    Some(d) => self.eval(d)?,
                    None => return Err(format!("{}: missing argument '{}'", a.fname, pname)),
                },
            };
            bound.push((pname.clone(), v));
            i += 1;
        }
        let mark = self.vars.len();
        for b in bound {
            self.vars.push(b);
        }
        self.depth += 1;
        let r = self.eval(&body);
        self.depth -= 1;
        self.vars.truncate(mark);
        r
    }

    fn call(&mut self, name: &str, a: Args) -> Result<Value, String> {
        let mut i = 0;
        while i < self.funcs.len() {
            if self.funcs[i].name == name {
                return self.call_user(i, a);
            }
            i += 1;
        }
        // Math.
        if let Some(v) = math_fn(name, &a)? {
            return Ok(v);
        }
        // Primitives.
        if let Some(m) = primitive(name, &a)? {
            return Ok(Value::Mesh(Box::new(place(m, &a)?)));
        }
        // Operations on meshes (first argument).
        self.op(name, a)
    }

    fn op(&mut self, name: &str, a: Args) -> Result<Value, String> {
        match name {
            "add" | "union" => {
                if a.pos.len() == 1 && a.kw("at").is_none() {
                    return Ok(Value::Mesh(Box::new(a.mesh(0, "parts")?)));
                }
                let base = a.mesh(0, "base")?;
                let tool = self.tool(&a)?;
                Ok(Value::Mesh(Box::new(boolean(&base, &tool, Op::Union))))
            }
            "cut" | "subtract" | "difference" => {
                let base = a.mesh(0, "base")?;
                let tool = self.tool(&a)?;
                Ok(Value::Mesh(Box::new(boolean(&base, &tool, Op::Subtract))))
            }
            "intersect" => {
                let base = a.mesh(0, "base")?;
                let tool = self.tool(&a)?;
                Ok(Value::Mesh(Box::new(boolean(&base, &tool, Op::Intersect))))
            }
            "move" | "translate" => {
                let m = a.mesh(0, "part")?;
                let t = match a.get(1, "x") {
                    Some(Value::List(_)) => a.vec3(1, "x", V3::zero())?,
                    _ => v3(a.num(1, "x", 0.0)?, a.num(2, "y", 0.0)?, a.num(3, "z", 0.0)?),
                };
                Ok(Value::Mesh(Box::new(m.transformed(&Mat::translate(t)))))
            }
            "rot" | "rotate" => {
                let m = a.mesh(0, "part")?;
                let r = match a.get(1, "rx") {
                    Some(Value::List(_)) => a.vec3(1, "rx", V3::zero())?,
                    _ => v3(a.num(1, "rx", 0.0)?, a.num(2, "ry", 0.0)?, a.num(3, "rz", 0.0)?),
                };
                let mut mm = m;
                if let Some(c) = a.kw("origin") {
                    let o = to_v3(c).unwrap_or(V3::zero());
                    let t = Mat::translate(o).mul(&Mat::euler_deg(r)).mul(&Mat::translate(o.neg()));
                    mm.transform(&t);
                } else {
                    mm.transform(&Mat::euler_deg(r));
                }
                Ok(Value::Mesh(Box::new(mm)))
            }
            "scale" => {
                let m = a.mesh(0, "part")?;
                let s = match a.get(1, "sx") {
                    Some(Value::List(_)) => a.vec3(1, "sx", v3(1.0, 1.0, 1.0))?,
                    _ => {
                        let sx = a.num(1, "sx", 1.0)?;
                        if a.pos.len() == 2 && a.kw.is_empty() {
                            V3::splat(sx)
                        } else {
                            v3(sx, a.num(2, "sy", 1.0)?, a.num(3, "sz", 1.0)?)
                        }
                    }
                };
                Ok(Value::Mesh(Box::new(m.transformed(&Mat::scale(s)))))
            }
            "mirror" => {
                let m = a.mesh(0, "part")?;
                let ax = axis_index(&a.word(1, "axis", "x"));
                let s = if ax == 0 {
                    v3(-1.0, 1.0, 1.0)
                } else if ax == 1 {
                    v3(1.0, -1.0, 1.0)
                } else {
                    v3(1.0, 1.0, -1.0)
                };
                let mm = m.transformed(&Mat::scale(s));
                Ok(Value::Mesh(Box::new(union_all(vec![m, mm]))))
            }
            "array" => {
                let m = a.mesh(0, "part")?;
                let n = a.num(1, "n", 2.0)? as usize;
                let step = a.vec3(2, "step", v3(1.0, 0.0, 0.0))?;
                Ok(Value::Mesh(Box::new(ops::array(&m, n, step))))
            }
            "radial" => {
                let m = a.mesh(0, "part")?;
                let n = a.num(1, "n", 6.0)? as usize;
                let r = a.num(2, "r", 0.0)?;
                let ax = axis_index(&a.word(3, "axis", "z"));
                Ok(Value::Mesh(Box::new(ops::radial(&m, n, r, ax))))
            }
            "bevel" | "fillet" | "chamfer" => {
                let m = a.mesh(0, "part")?;
                let sel = a.word(1, "edges", "all");
                let w = a.num(2, "w", 0.1)?;
                let segs = a.num(3, "segs", if name == "fillet" { 4.0 } else { 1.0 })? as usize;
                Ok(Value::Mesh(Box::new(ops::bevel(&m, &sel, w, segs))))
            }
            "shell" | "solidify" | "hollow" => {
                let m = a.mesh(0, "part")?;
                let t = a.num(1, "t", 0.1)?;
                let open = a.boolean(2, "open_top", name == "shell");
                Ok(Value::Mesh(Box::new(ops::shell(&m, t, open))))
            }
            "offset" => {
                let m = a.mesh(0, "part")?;
                let t = a.num(1, "t", 0.1)?;
                Ok(Value::Mesh(Box::new(ops::offset_inward(&m, -t))))
            }
            "subsurf" | "subdivide" => {
                let m = a.mesh(0, "part")?;
                let l = a.num(1, "levels", 1.0)? as usize;
                Ok(Value::Mesh(Box::new(ops::subsurf(&m, l))))
            }
            "align" => {
                let m = a.mesh(0, "part")?;
                let ax = axis_index(&a.word(1, "axis", "z"));
                let mode = a.word(2, "mode", "center");
                let val = a.num(3, "val", 0.0)?;
                Ok(Value::Mesh(Box::new(ops::align(&m, ax, &mode, val))))
            }
            "align_z0" => {
                let m = a.mesh(0, "part")?;
                let z = a.num(1, "z", 0.0)?;
                Ok(Value::Mesh(Box::new(ops::align(&m, 2, "min", z))))
            }
            "on" => {
                let m = a.mesh(0, "part")?;
                let base = a.mesh(1, "base")?;
                let (_, hi) = base.bbox();
                Ok(Value::Mesh(Box::new(ops::align(&m, 2, "min", hi.z))))
            }
            "mat" | "material" => {
                let mut m = a.mesh(0, "part")?;
                apply_material(&mut m.mat, &a, 1)?;
                Ok(Value::Mesh(Box::new(m)))
            }
            "color" => {
                let mut m = a.mesh(0, "part")?;
                let c = match a.get(1, "r") {
                    Some(Value::List(_)) => a.vec3(1, "r", m.mat.color)?,
                    _ => v3(a.num(1, "r", 0.8)?, a.num(2, "g", 0.8)?, a.num(3, "b", 0.8)?),
                };
                m.mat.color = c;
                Ok(Value::Mesh(Box::new(m)))
            }
            "shader" => {
                let mut m = a.mesh(0, "part")?;
                m.mat.shader = a.word(1, "kind", "");
                if let Some(v) = a.kw("color2") {
                    m.mat.color2 = to_v3(v).unwrap_or(m.mat.color2);
                }
                if let Some(Value::Num(s)) = a.kw("scale") {
                    m.mat.shader_scale = *s;
                }
                if let Some(Value::Num(s)) = a.kw("bump") {
                    m.mat.bump = *s;
                }
                Ok(Value::Mesh(Box::new(m)))
            }
            "smooth" => {
                if a.pos.is_empty() || !matches!(a.pos[0], Value::Mesh(_) | Value::List(_)) {
                    self.scene.default_smooth = a.num(0, "angle", 35.0)?;
                    return Ok(Value::None);
                }
                let mut m = a.mesh(0, "part")?;
                m.smooth = a.num(1, "angle", 35.0)?;
                Ok(Value::Mesh(Box::new(m)))
            }
            "flat" => {
                if a.pos.is_empty() {
                    self.scene.default_smooth = 0.0;
                    return Ok(Value::None);
                }
                let mut m = a.mesh(0, "part")?;
                m.smooth = 0.0;
                Ok(Value::Mesh(Box::new(m)))
            }
            "units" => {
                self.scene.units = a.word(0, "unit", "m");
                Ok(Value::None)
            }
            "del" => {
                let n = a.word(0, "name", "");
                self.scene.del_part(&n);
                Ok(Value::None)
            }
            "section" => {
                let m = a.mesh(0, "part")?;
                let z = a.num(1, "z", 0.0)?;
                let (area, loops) = ops::section(&m, z);
                self.scene.log.push(format!("section z={}: area={:.4} loops={}", fmt_num(z), area, loops));
                Ok(Value::List(vec![Value::Num(area), Value::Num(loops as f64)]))
            }
            "clearance" => {
                let m1 = a.mesh(0, "a")?;
                let m2 = a.mesh(1, "b")?;
                let d = clearance(&m1, &m2);
                self.scene.log.push(format!("clearance: {:.4}", d));
                Ok(Value::Num(d))
            }
            "volume" => {
                let m = a.mesh(0, "part")?;
                Ok(Value::Num(m.volume()))
            }
            "bbox" => {
                let m = a.mesh(0, "part")?;
                let (lo, hi) = m.bbox();
                Ok(Value::List(vec![v3val(lo), v3val(hi)]))
            }
            "print" => {
                let mut s = String::new();
                for v in &a.pos {
                    s.push_str(&show(v));
                    s.push(' ');
                }
                self.scene.log.push(s);
                Ok(Value::None)
            }
            // --------------------------------------------- lighting & rendering
            "light" | "lamp" => {
                let kind = a.word(0, "kind", "point");
                let l = Light {
                    kind: kind.clone(),
                    pos: a.vec3(99, "at", v3(3.0, -3.0, 5.0))?,
                    dir: a.vec3(99, "dir", v3(-0.3, 0.4, -1.0))?.norm(),
                    color: a.vec3(99, "color", v3(1.0, 1.0, 1.0))?,
                    power: a.num(99, "power", if kind == "sun" { 3.0 } else { 800.0 })?,
                    radius: a.num(99, "radius", if kind == "sun" { 0.5 } else { 0.1 })?,
                    angle: a.num(99, "angle", 45.0)?,
                    blend: a.num(99, "blend", 0.15)?,
                    size: a.num(99, "size", 1.0)?,
                };
                let mut l = l;
                if let Some(t) = a.kw("look") {
                    if let Some(tv) = to_v3(t) {
                        l.dir = tv.sub(l.pos).norm();
                    }
                }
                if let Some(Value::Num(s)) = a.kw("strength") {
                    l.power = *s;
                }
                self.scene.lights.push(l);
                Ok(Value::None)
            }
            "sun" => {
                let mut l = Light {
                    kind: String::from("sun"),
                    pos: V3::zero(),
                    dir: a.vec3(0, "dir", v3(-0.4, 0.5, -0.75))?.norm(),
                    color: a.vec3(99, "color", v3(1.0, 0.96, 0.9))?,
                    power: a.num(99, "strength", 3.0)?,
                    radius: a.num(99, "angle", 0.5)?,
                    angle: 0.0,
                    blend: 0.0,
                    size: 0.0,
                };
                if let Some(Value::Num(p)) = a.kw("power") {
                    l.power = *p;
                }
                self.scene.lights.push(l);
                Ok(Value::None)
            }
            "camera" => {
                let c = &mut self.scene.camera;
                c.pos = a.vec3(0, "at", c.pos)?;
                c.target = a.vec3(1, "look", c.target)?;
                c.fov = a.num(99, "fov", c.fov)?;
                c.aperture = a.num(99, "aperture", c.aperture)?;
                c.focus = a.num(99, "focus", c.focus)?;
                c.ortho = a.boolean(99, "ortho", c.ortho);
                c.set = true;
                Ok(Value::None)
            }
            "world" | "sky" => {
                let w = &mut self.scene.world;
                w.sky = false;
                if let Some(c) = a.kw("color") {
                    let c = to_v3(c).unwrap_or(w.top);
                    w.top = c;
                    w.horizon = c;
                    w.bottom = c;
                }
                w.top = a.vec3(99, "top", w.top)?;
                w.horizon = a.vec3(99, "horizon", w.horizon)?;
                w.bottom = a.vec3(99, "bottom", w.bottom)?;
                w.strength = a.num(99, "strength", w.strength)?;
                w.fog = a.num(99, "fog", w.fog)?;
                w.fog_color = a.vec3(99, "fog_color", w.fog_color)?;
                if let Some(d) = a.kw("sun") {
                    if let Some(dv) = to_v3(d) {
                        w.sun_dir = dv.norm();
                        if w.sun_strength == 0.0 {
                            w.sun_strength = 3.0;
                        }
                    }
                }
                w.sun_strength = a.num(99, "sun_strength", w.sun_strength)?;
                w.sun_color = a.vec3(99, "sun_color", w.sun_color)?;
                w.sun_size = a.num(99, "sun_size", w.sun_size)?;
                Ok(Value::None)
            }
            "render" | "settings" => {
                let r = &mut self.scene.render;
                if let Some(s) = a.kw("size") {
                    if let Value::List(xs) = s {
                        if xs.len() == 2 {
                            if let (Value::Num(w), Value::Num(h)) = (&xs[0], &xs[1]) {
                                r.width = *w as usize;
                                r.height = *h as usize;
                            }
                        }
                    } else if let Value::Num(w) = s {
                        r.width = *w as usize;
                        r.height = *w as usize;
                    }
                }
                r.spp = a.num(99, "spp", r.spp as f64)? as usize;
                r.bounces = a.num(99, "bounces", r.bounces as f64)? as usize;
                r.denoise = a.boolean(99, "denoise", r.denoise);
                r.exposure = a.num(99, "exposure", r.exposure)?;
                r.ground = a.boolean(99, "ground", r.ground);
                r.view = a.word(99, "view", &r.view.clone());
                r.tonemap = a.word(99, "tonemap", &r.tonemap.clone());
                r.threads = a.num(99, "threads", r.threads as f64)? as usize;
                r.studio = a.boolean(99, "studio", r.studio);
                r.seed = a.num(99, "seed", r.seed as f64)? as u64;
                r.clamp = a.num(99, "clamp", r.clamp)?;
                Ok(Value::None)
            }
            "ground" | "floor" => {
                let r = &mut self.scene.render;
                r.ground = true;
                let mut gm = r.ground_mat.clone();
                apply_material(&mut gm, &a, 0)?;
                r.ground_mat = gm;
                Ok(Value::None)
            }
            _ => Err(format!("unknown function '{}' (see `bob spec`)", name)),
        }
    }

    /// The tool of add/cut/intersect, placed at every point of at=.
    fn tool(&mut self, a: &Args) -> Result<Mesh, String> {
        let t = a.mesh(1, "tool")?;
        match a.kw("at") {
            Some(v) => {
                let ps = placements(v).ok_or(format!("{}: at= must be (x,y,z) or a list of them", a.fname))?;
                let mut parts = Vec::new();
                for p in ps {
                    parts.push(t.transformed(&Mat::translate(p)));
                }
                Ok(union_all(parts))
            }
            None => Ok(t),
        }
    }
}

fn v3val(p: V3) -> Value {
    Value::List(vec![Value::Num(p.x), Value::Num(p.y), Value::Num(p.z)])
}

pub fn show(v: &Value) -> String {
    match v {
        Value::Num(n) => fmt_num(*n),
        Value::Str(s) => s.clone(),
        Value::Sym(s) => s.clone(),
        Value::None => String::from("none"),
        Value::Mesh(m) => format!("<mesh V={} F={}>", m.verts.len(), m.faces.len()),
        Value::List(xs) => {
            let mut s = String::from("[");
            let mut first = true;
            for x in xs {
                if !first {
                    s.push_str(", ");
                }
                first = false;
                s.push_str(&show(x));
            }
            s.push(']');
            s
        }
    }
}

fn apply_material(m: &mut Material, a: &Args, first: usize) -> Result<(), String> {
    let mut preset_emit = false;
    if let Some(Value::Str(n)) = a.get(first, "name") {
        m.name = n.clone();
        preset(m, &n.clone());
        preset_emit = m.emissive.max_comp() > 0.0;
    }
    if let Some(c) = a.kw("color") {
        let c3 = to_v3(c).ok_or(String::from("mat: color must be (r,g,b)"))?;
        m.color = c3;
        // An emissive preset glows in the colour given with it.
        if preset_emit {
            m.emissive = c3;
        }
        if let Value::List(xs) = c {
            if xs.len() == 4 {
                if let Value::Num(al) = xs[3] {
                    m.alpha = al;
                }
            }
        }
    }
    m.metallic = a.num(99, "metallic", m.metallic)?;
    m.roughness = a.num(99, "roughness", m.roughness)?;
    m.alpha = a.num(99, "alpha", m.alpha)?;
    m.transmission = a.num(99, "transmission", m.transmission)?;
    m.ior = a.num(99, "ior", m.ior)?;
    m.clearcoat = a.num(99, "clearcoat", m.clearcoat)?;
    m.sheen = a.num(99, "sheen", m.sheen)?;
    m.emission_strength = a.num(99, "emission_strength", m.emission_strength)?;
    m.emissive = a.vec3(99, "emissive", m.emissive)?;
    if let Some(Value::Num(s)) = a.kw("emission") {
        m.emission_strength = *s;
        if m.emissive.max_comp() == 0.0 {
            m.emissive = m.color;
        }
    }
    if let Some(s) = a.kw("shader") {
        m.shader = match s {
            Value::Str(x) => x.clone(),
            Value::Sym(x) => x.clone(),
            _ => String::new(),
        };
    }
    m.color2 = a.vec3(99, "color2", m.color2)?;
    m.shader_scale = a.num(99, "scale", m.shader_scale)?;
    m.bump = a.num(99, "bump", m.bump)?;
    Ok(())
}

/// Named material presets, applied before explicit parameters.
fn preset(m: &mut Material, name: &str) {
    let n = name.to_lowercase();
    if n.contains("steel") || n.contains("chrome") || n.contains("aluminum") || n.contains("aluminium") || n.contains("metal") {
        m.metallic = 1.0;
        m.roughness = if n.contains("brushed") { 0.3 } else if n.contains("chrome") { 0.05 } else { 0.2 };
        m.color = if n.contains("aluminum") || n.contains("aluminium") { v3(0.91, 0.92, 0.92) } else { v3(0.75, 0.76, 0.78) };
    } else if n.contains("gold") || n.contains("brass") {
        m.metallic = 1.0;
        m.roughness = 0.2;
        m.color = if n.contains("brass") { v3(0.89, 0.72, 0.42) } else { v3(1.0, 0.78, 0.34) };
    } else if n.contains("copper") {
        m.metallic = 1.0;
        m.roughness = 0.25;
        m.color = v3(0.95, 0.64, 0.54);
    } else if n.contains("glass") {
        m.transmission = 1.0;
        m.roughness = 0.0;
        m.ior = 1.5;
        m.color = v3(0.98, 0.99, 1.0);
    } else if n.contains("water") {
        m.transmission = 1.0;
        m.roughness = 0.0;
        m.ior = 1.33;
        m.color = v3(0.9, 0.97, 1.0);
    } else if n.contains("plastic") {
        m.roughness = 0.35;
        m.clearcoat = 0.3;
    } else if n.contains("rubber") {
        m.roughness = 0.9;
        m.color = v3(0.05, 0.05, 0.05);
    } else if n.contains("ceramic") || n.contains("porcelain") {
        m.roughness = 0.15;
        m.clearcoat = 0.8;
        m.color = v3(0.92, 0.91, 0.88);
    } else if n.contains("wood") || n.contains("oak") || n.contains("walnut") {
        m.shader = String::from("wood");
        m.roughness = 0.55;
        m.color = if n.contains("walnut") { v3(0.33, 0.2, 0.12) } else { v3(0.62, 0.43, 0.25) };
        m.color2 = m.color.mul(0.6);
        m.shader_scale = 6.0;
    } else if n.contains("marble") {
        m.shader = String::from("marble");
        m.roughness = 0.12;
        m.clearcoat = 0.6;
        m.color = v3(0.93, 0.92, 0.9);
        m.color2 = v3(0.35, 0.36, 0.4);
    } else if n.contains("concrete") || n.contains("stone") {
        m.shader = String::from("noise");
        m.roughness = 0.85;
        m.color = v3(0.55, 0.54, 0.52);
        m.color2 = v3(0.42, 0.41, 0.4);
        m.bump = 0.3;
    } else if n.contains("fabric") || n.contains("velvet") || n.contains("cloth") {
        m.roughness = 0.95;
        m.sheen = 1.0;
    } else if n.contains("emit") || n.contains("neon") || n.contains("lamp") {
        m.emissive = m.color;
        m.emission_strength = 5.0;
    }
}

fn clearance(a: &Mesh, b: &Mesh) -> f64 {
    // Point-to-triangle distance from the vertices of each mesh to the other.
    let (va, ta) = a.tri_mesh();
    let (vb, tb) = b.tri_mesh();
    let mut best = 1e300;
    for p in &va {
        for t in &tb {
            let d = point_tri_dist(*p, vb[t[0] as usize], vb[t[1] as usize], vb[t[2] as usize]);
            if d < best {
                best = d;
            }
        }
    }
    for p in &vb {
        for t in &ta {
            let d = point_tri_dist(*p, va[t[0] as usize], va[t[1] as usize], va[t[2] as usize]);
            if d < best {
                best = d;
            }
        }
    }
    best
}

pub fn point_tri_dist(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.len();
    }
    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.len();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return p.sub(a.add(ab.mul(v))).len();
    }
    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.len();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return p.sub(a.add(ac.mul(w))).len();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return p.sub(b.add(c.sub(b).mul(w))).len();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    p.sub(a.add(ab.mul(v)).add(ac.mul(w))).len()
}

fn binop(op: &str, a: Value, b: Value) -> Result<Value, String> {
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => {
            let r = match op {
                "+" => x + y,
                "-" => x - y,
                "*" => x * y,
                "/" => {
                    if y == 0.0 {
                        return Err(String::from("division by zero"));
                    }
                    x / y
                }
                "//" => {
                    if y == 0.0 {
                        return Err(String::from("division by zero"));
                    }
                    (x / y).floor()
                }
                "%" => {
                    if y == 0.0 {
                        return Err(String::from("modulo by zero"));
                    }
                    x - y * (x / y).floor()
                }
                "**" => x.powf(y),
                "==" => bool_num(x == y),
                "!=" => bool_num(x != y),
                "<" => bool_num(x < y),
                ">" => bool_num(x > y),
                "<=" => bool_num(x <= y),
                ">=" => bool_num(x >= y),
                _ => return Err(format!("unknown operator {}", op)),
            };
            Ok(Value::Num(r))
        }
        (Value::Str(x), y) if op == "+" => Ok(Value::Str(format!("{}{}", x, show(&y)))),
        (x, Value::Str(y)) if op == "+" => Ok(Value::Str(format!("{}{}", show(&x), y))),
        (Value::Str(x), Value::Str(y)) if op == "==" => Ok(Value::Num(bool_num(x == y))),
        (Value::Sym(x), Value::Sym(y)) if op == "==" => Ok(Value::Num(bool_num(x == y))),
        (Value::List(mut x), Value::List(y)) if op == "+" => {
            for v in y {
                x.push(v);
            }
            Ok(Value::List(x))
        }
        (Value::List(x), Value::Num(s)) if op == "*" || op == "/" => {
            let mut out = Vec::new();
            for v in x {
                match v {
                    Value::Num(n) => out.push(Value::Num(if op == "*" { n * s } else { n / s })),
                    _ => return Err(String::from("vector arithmetic needs numbers")),
                }
            }
            Ok(Value::List(out))
        }
        (Value::Mesh(x), Value::Mesh(y)) => match op {
            "+" => Ok(Value::Mesh(Box::new(boolean(&x, &y, Op::Union)))),
            "-" => Ok(Value::Mesh(Box::new(boolean(&x, &y, Op::Subtract)))),
            "*" => Ok(Value::Mesh(Box::new(boolean(&x, &y, Op::Intersect)))),
            _ => Err(format!("cannot apply {} to meshes", op)),
        },
        (a, b) => Err(format!("cannot apply '{}' to a {} and a {}", op, a.kind(), b.kind())),
    }
}

fn bool_num(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn math_fn(name: &str, a: &Args) -> Result<Option<Value>, String> {
    let f1 = |a: &Args| -> Result<f64, String> { a.req(0, "x") };
    let r = match name {
        "sqrt" => {
            let x = f1(a)?;
            if x < 0.0 {
                return Err(String::from("sqrt of a negative number"));
            }
            x.sqrt()
        }
        "sin" => f1(a)?.sin(),
        "cos" => f1(a)?.cos(),
        "tan" => f1(a)?.tan(),
        "asin" => clamp(f1(a)?, -1.0, 1.0).asin(),
        "acos" => clamp(f1(a)?, -1.0, 1.0).acos(),
        "atan" => f1(a)?.atan(),
        "atan2" => a.req(0, "y")?.atan2(a.req(1, "x")?),
        "abs" => f1(a)?.abs(),
        "floor" => f1(a)?.floor(),
        "ceil" => f1(a)?.ceil(),
        "round" => f1(a)?.round(),
        "radians" => deg(f1(a)?),
        "degrees" => f1(a)? * 180.0 / PI,
        "exp" => f1(a)?.exp(),
        "log" => f1(a)?.ln(),
        "pow" => a.req(0, "x")?.powf(a.req(1, "y")?),
        "int" => f1(a)?.trunc(),
        "float" => f1(a)?,
        "min" | "max" => {
            let mut xs: Vec<f64> = Vec::new();
            let items: Vec<Value> = if a.pos.len() == 1 {
                match &a.pos[0] {
                    Value::List(v) => v.clone(),
                    v => vec![v.clone()],
                }
            } else {
                a.pos.clone()
            };
            for v in items {
                match v {
                    Value::Num(n) => xs.push(n),
                    _ => return Err(format!("{} needs numbers", name)),
                }
            }
            if xs.is_empty() {
                return Err(format!("{} of nothing", name));
            }
            let mut best = xs[0];
            for x in xs {
                if (name == "min" && x < best) || (name == "max" && x > best) {
                    best = x;
                }
            }
            best
        }
        "len" => match a.pos.get(0) {
            Some(Value::List(v)) => v.len() as f64,
            Some(Value::Str(s)) => s.len() as f64,
            _ => return Err(String::from("len needs a list or a string")),
        },
        "sum" => match a.pos.get(0) {
            Some(Value::List(v)) => {
                let mut s = 0.0;
                for x in v {
                    match x {
                        Value::Num(n) => s += *n,
                        _ => return Err(String::from("sum needs numbers")),
                    }
                }
                s
            }
            _ => return Err(String::from("sum needs a list")),
        },
        "range" => {
            let (lo, hi, step) = if a.pos.len() >= 2 {
                (a.req(0, "start")?, a.req(1, "stop")?, a.num(2, "step", 1.0)?)
            } else {
                (0.0, a.req(0, "stop")?, 1.0)
            };
            if step == 0.0 {
                return Err(String::from("range step is zero"));
            }
            let mut out = Vec::new();
            let mut x = lo;
            while (step > 0.0 && x < hi - 1e-12) || (step < 0.0 && x > hi + 1e-12) {
                out.push(Value::Num(x));
                x += step;
                if out.len() > 1_000_000 {
                    return Err(String::from("range too long"));
                }
            }
            return Ok(Some(Value::List(out)));
        }
        "linspace" => {
            let lo = a.req(0, "start")?;
            let hi = a.req(1, "stop")?;
            let n = a.num(2, "n", 10.0)? as usize;
            let mut out = Vec::new();
            let mut i = 0;
            while i < n {
                let t = if n > 1 { (i as f64) / ((n - 1) as f64) } else { 0.0 };
                out.push(Value::Num(lo + (hi - lo) * t));
                i += 1;
            }
            return Ok(Some(Value::List(out)));
        }
        "str" => return Ok(Some(Value::Str(show(a.pos.get(0).unwrap_or(&Value::None))))),
        "zip" => {
            match (a.pos.get(0), a.pos.get(1)) {
                (Some(Value::List(x)), Some(Value::List(y))) => {
                    let mut out = Vec::new();
                    let mut i = 0;
                    while i < x.len() && i < y.len() {
                        out.push(Value::List(vec![x[i].clone(), y[i].clone()]));
                        i += 1;
                    }
                    return Ok(Some(Value::List(out)));
                }
                _ => return Err(String::from("zip needs two lists")),
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(Value::Num(r)))
}

fn segs_of(a: &Args, dflt: f64) -> Result<usize, String> {
    let s = a.num(99, "segs", dflt)?;
    if s < 3.0 {
        return Err(format!("{}: segs must be at least 3", a.fname));
    }
    if s > 4096.0 {
        return Err(format!("{}: segs must be at most 4096", a.fname));
    }
    Ok(s as usize)
}

fn primitive(name: &str, a: &Args) -> Result<Option<Mesh>, String> {
    let m = match name {
        "box" | "cube" => {
            let sx = a.num(0, "sx", 1.0)?;
            let sy = if a.pos.len() >= 2 || a.kw("sy").is_some() { a.num(1, "sy", sx)? } else { sx };
            let sz = if a.pos.len() >= 3 || a.kw("sz").is_some() { a.num(2, "sz", sx)? } else { sx };
            if sx <= 0.0 || sy <= 0.0 || sz <= 0.0 {
                return Err(String::from("box: sizes must be positive"));
            }
            make_box(sx, sy, sz)
        }
        "cyl" | "cylinder" => {
            let r = a.num(0, "r", 0.5)?;
            let h = a.num(1, "h", 1.0)?;
            let segs = match a.get(2, "segs") {
                Some(Value::Num(s)) => *s as usize,
                _ => segs_of(a, 32.0)?,
            };
            if r <= 0.0 || h <= 0.0 || segs < 3 {
                return Err(String::from("cyl: r and h must be positive and segs >= 3"));
            }
            let mut m = make_cyl(r, h, segs);
            orient_axis(&mut m, &a.word(99, "axis", "z"));
            m
        }
        "cone" => {
            let r0 = a.num(0, "r0", 0.5)?;
            let r1 = a.num(1, "r1", 0.0)?;
            let h = a.num(2, "h", 1.0)?;
            let segs = segs_of(a, 32.0)?;
            let mut m = make_cone(r0, r1, h, segs);
            orient_axis(&mut m, &a.word(99, "axis", "z"));
            m
        }
        "sphere" | "uvsphere" => {
            let r = a.num(0, "r", 0.5)?;
            let segs = segs_of(a, 32.0)?;
            let rings = a.num(99, "rings", (segs / 2) as f64)? as usize;
            make_sphere(r, segs, if rings < 2 { 2 } else { rings })
        }
        "icosphere" => {
            let r = a.num(0, "r", 0.5)?;
            let sd = a.num(1, "subdiv", 1.0)? as usize;
            make_icosphere(r, if sd > 6 { 6 } else { sd })
        }
        "torus" => {
            let big = a.num(0, "R", 1.0)?;
            let r = a.num(1, "r", 0.25)?;
            let segs = segs_of(a, 32.0)?;
            let rings = a.num(99, "rings", 16.0)? as usize;
            let mut m = make_torus(big, r, segs, rings);
            orient_axis(&mut m, &a.word(99, "axis", "z"));
            m
        }
        "pipe" | "tube_cyl" => {
            let ro = a.num(0, "ro", 0.5)?;
            let ri = a.num(1, "ri", 0.4)?;
            let h = a.num(2, "h", 1.0)?;
            if ri >= ro {
                return Err(String::from("pipe: ri must be less than ro"));
            }
            let segs = segs_of(a, 32.0)?;
            let mut m = make_pipe(ro, ri, h, segs);
            orient_axis(&mut m, &a.word(99, "axis", "z"));
            m
        }
        "revolve" | "lathe" => {
            let prof = a.get(0, "profile").and_then(to_pts2).ok_or(String::from("revolve: profile must be [(r, z), ...]"))?;
            let segs = segs_of(a, 32.0)?;
            revolve(&prof, segs, 0.0)
        }
        "extrude2d" | "prism" => {
            let pts = a.get(0, "pts").and_then(to_pts2).ok_or(String::from("extrude2d: points must be [(x, y), ...]"))?;
            let z0 = a.num(1, "z0", 0.0)?;
            let z1 = a.num(2, "z1", 1.0)?;
            let mut m = extrude2d(&pts, z0, z1);
            if let Some(Value::List(holes)) = a.kw("holes") {
                for h in holes {
                    let hp = to_pts2(h).ok_or(String::from("extrude2d: bad hole"))?;
                    let d = (z1 - z0).abs();
                    let hm = extrude2d(&hp, fmin(z0, z1) - d, fmax(z0, z1) + d);
                    m = boolean(&m, &hm, Op::Subtract);
                }
            }
            m
        }
        "polygon" | "ngon" => {
            let n = a.num(0, "n", 6.0)? as usize;
            let r = a.num(1, "r", 0.5)?;
            let h = a.num(2, "h", 1.0)?;
            let mut pts = Vec::new();
            let mut i = 0;
            while i < n {
                let t = 2.0 * PI * (i as f64) / (n as f64);
                pts.push((r * t.cos(), r * t.sin()));
                i += 1;
            }
            extrude2d(&pts, -h * 0.5, h * 0.5)
        }
        "tube" => {
            let path = a.get(0, "path").and_then(to_pts3).ok_or(String::from("tube: path must be [(x,y,z), ...]"))?;
            let r = a.num(1, "r", 0.05)?;
            let segs = segs_of(a, 16.0)?;
            tube(&path, r, segs, a.boolean(99, "closed", false))
        }
        "arc_tube" => {
            let c = a.vec3(0, "center", V3::zero())?;
            let rx = a.num(99, "rx", 0.5)?;
            let rz = a.num(99, "rz", 0.5)?;
            let s = a.num(99, "start", -90.0)?;
            let e = a.num(99, "end", 90.0)?;
            let r = a.num(99, "r", 0.05)?;
            let n = 24;
            let mut path = Vec::new();
            let mut i = 0;
            while i <= n {
                let t = deg(s + (e - s) * (i as f64) / (n as f64));
                path.push(v3(c.x + rx * t.cos(), c.y, c.z + rz * t.sin()));
                i += 1;
            }
            tube(&path, r, 12, false)
        }
        "plane" => {
            let sx = a.num(0, "sx", 1.0)?;
            let sy = a.num(1, "sy", sx)?;
            make_box(sx, sy, a.num(99, "t", 0.001)?)
        }
        _ => return Ok(None),
    };
    Ok(Some(m))
}

fn orient_axis(m: &mut Mesh, axis: &str) {
    if axis == "x" || axis == "X" {
        m.transform(&Mat::rot_y(PI * 0.5));
    } else if axis == "y" || axis == "Y" {
        m.transform(&Mat::rot_x(-PI * 0.5));
    }
}

/// Applies the shared placement keywords of primitives: rot=, z0=, at=.
fn place(mut m: Mesh, a: &Args) -> Result<Mesh, String> {
    if let Some(r) = a.kw("rot") {
        let rv = to_v3(r).ok_or(format!("{}: rot= must be (rx, ry, rz)", a.fname))?;
        m.transform(&Mat::euler_deg(rv));
    }
    if let Some(Value::Num(z0)) = a.kw("z0") {
        let (lo, _) = m.bbox();
        m.transform(&Mat::translate(v3(0.0, 0.0, *z0 - lo.z)));
    }
    if let Some(at) = a.kw("at") {
        let ps = placements(at).ok_or(format!("{}: at= must be (x,y,z) or a list of them", a.fname))?;
        if ps.len() == 1 {
            m.transform(&Mat::translate(ps[0]));
        } else {
            let mut parts = Vec::new();
            for p in ps {
                parts.push(m.transformed(&Mat::translate(p)));
            }
            m = union_all(parts);
        }
    }
    Ok(m)
}

pub const SPEC: &str = r#"Bob-Pipe (Z-up metres; Sculta-Pipe compatible; # comments; scalars persist)
name = expr | op(...) | ...   (lines may start with |; _tmp names stay local; def f(a=1)=expr; [e for i in range(n) if c]; a if c else b)
math: + - * / // % ** sqrt sin cos tan asin acos atan atan2 abs floor ceil round min max len sum range linspace zip pi radians degrees
Prims (at=(x,y,z)|[...], z0=Z, rot=(rx,ry,rz) degrees):
 box(sx,sy,sz) cyl(r,h,segs=32,axis=z) cone(r0,r1,h) sphere(r,segs=32,rings=16) icosphere(r,subdiv) torus(R,r) pipe(ro,ri,h)
 revolve([(r,z),...],segs=32) extrude2d([(x,y),...],z0,z1,holes=) polygon(n,r,h) tube([(x,y,z),...],r) arc_tube(center=,rx=,rz=,start=,end=,r=) plane(sx,sy)
Ops: add(b,at=) cut(b,at=) intersect(b)  (also a+b, a-b, a*b)  mirror(x|y|z) array(n,step) radial(n,r=,axis=)
 bevel(vertical|top_rim|bottom_rim|outer_rim|rim|convex|all, w, segs=1) shell(t,open_top=true) solidify(t) subsurf(levels)
 move(x,y,z) rot(rx,ry,rz,origin=) scale(s|sx,sy,sz) align(x|y|z,min|center|max,val) on(base) align_z0(z)
 smooth(angle=35) flat() units("mm") del("name") section(part,z) clearance(a,b) volume(p) bbox(p) print(...)
Materials (Principled BSDF): mat(name, color=(r,g,b[,a]), metallic=, roughness=, transmission=, ior=, clearcoat=, sheen=,
 emissive=(r,g,b), emission=strength, shader=checker|noise|marble|wood|gradient|brick|voronoi|wave|stripes, color2=, scale=, bump=)
 presets by name: steel brushed_steel chrome aluminum gold brass copper glass water plastic rubber ceramic wood walnut marble concrete fabric neon
Lighting: light("point"|"spot"|"area"|"sun", at=, dir=|look=, color=, power=W, radius=, angle=deg, blend=, size=) sun(dir, strength=)
 world(top=, horizon=, bottom=, color=, strength=, sun=(x,y,z), sun_strength=, fog=) camera(at, look, fov=40, aperture=, focus=)
 render(size=(w,h), spp=32, bounces=6, denoise=true, exposure=0, ground=true, view=iso|front|top|right, tonemap=aces|filmic|none, studio=false, clamp=10)
 ground(color=, roughness=, shader=...)
CLI: bob eval [--json] [--out f.glb|.stl|.obj] [--render f.png] [--scene] script   bob spec   bob inspect f.stl"#;
