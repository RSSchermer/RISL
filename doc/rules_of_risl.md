# The Rules of RISL

This document gives an informal description of the Rust-Integrated Shading Language, a language extension for the
[Rust](https://rust-lang.org/) programming language. RISL's purpose is to allow you to write Rust code that can be 
executed on a GPU, by adding some restrictions and extensions to the base Rust programming language. Specifically,
base-RISL produces shader artifacts that are executable on any [WebGPU](https://webgpu.org/)-capable platform (a
WebGPU-capable web-browser, or a "native" platform matching [WebGPU's system requirements](https://github.com/gpuweb/gpuweb/wiki/System-Requirements)).
To achieve this, RISL adds three main extensions:

- A [GPU effect](#the-gpu-effect) that can be applied to certain Rust language items (e.g., functions, structs, traits), 
  that places some additional restrictions on these items to ensure that they are "GPU-compatible".
- [Shader modules](#shader-modules), an extension to a regular Rust `mod` item that describes a unit of GPU-executable 
  code.
- [Artifact-generating macros](TODO) that take a shader module path as input, and produce shader code and metadata 
  constants.

The enforcement of RISL's additional rules, and the generation of the shader artifacts, is done by the RISL compiler. 
The RISL compiler is an extended version of the Rust compiler. For details on how to install and use the RISL compiler,
refer to the [README](../README.md) of the RISL project.

Rust items marked the GPU effect, shader modules, and artifact generating macros, can exist alongside regular Rust
code, in regular Rust crates. Items marked with the GPU-effect are just regular Rust items with some additional 
restrictions. You can use such functions, traits, and types from regular "CPU-side" Rust code as if they were just 
regular functions, traits, and types (although some of the GPU functions you write may require call argument values that 
are only available in a shader module context, and so are not practically callable from CPU code). This allows reuse of 
the same code on both the CPU and the GPU. This also facilitates the writing of tests for GPU code, through the same 
methods used for testing regular Rust code.

Except for the artifact-generating macros, RISL is designed to be compilable with a regular Rust compiler. This means 
that for library crates that are meant to be usable on both the CPU and GPU, library users that are only interested in 
using the library on the CPU-side, do not need the RISL compiler. Of course, when compiling on a regular Rust compiler, 
none of RISL's additional rules are enforced. If you intend to publish a library crate that contains publicly visible 
RISL constructs, please do make sure you library observes the rules of RISL, by verifying that it compiles not just on a 
regular Rust compiler, but also on the RISL compiler.

## The GPU effect

The Rust language has several keywords that you will sometimes see referred to as "effect qualifiers". Examples are the
`unsafe`, `async`, and `const` qualifiers. When these qualifiers are used on a function item or a code block, they 
typically impose additional restrictions, and in return offer some additional behavior that is not available to code 
that has not been marked with the qualifier. For example, if you add the `const` effect to a function, one of the 
restrictions this function is subject to, is that it may only call `const`-compatible functions (other functions that 
have also been marked with the `const` effect). In return, `const` functions can be evaluated at compile-time, and as 
such, can be used to initialize constant values.

RISL adds a "GPU" effect. Since RISL code is meant to be compilable with a regular Rust compiler, this effect is not
added with a custom `gpu` keyword, but rather as a `#[gpu]` attribute. This attribute is backed by the `risl::gpu`
attribute macro available in the `risl` crate. You may either use the fully qualified path (`#[risl::gpu]`) or import 
the macro with a use statement (`use risl::gpu;`) and use it as `#[gpu]`. The `risl` crate also provides a `prelude` 
module that is meant to be glob-imported (`use risl::prelude::*;`), which re-exports the `gpu` attribute macro and other 
useful items. The examples in this document will use the `#[gpu]` syntax rather than the fully qualified path, and 
assume that the macro was imported, either separately or as part of the RISL prelude.

The GPU effect is most closely analogous to the aforementioned `const` effect. For example, as is the case for the
`const` effect, functions marked with the GPU effect can only call GPU-compatible functions. If you are familiar with 
Rust's `const` functions and `const` traits, then the GPU effect should feel similar.

### Valid places for the `gpu` attribute

The `gpu` attribute may appear in the following places:

- As an external attribute on a `struct` item.
- As an external attribute on an `enum` item.
- As an external attribute on a standalone `fn` item (not part of an `impl` block).
- As an external attribute on an associated `fn` item that is part of an inherent implementation block (*not* a trait 
  implementation block).
- As an external attribute on a `trait` item.
- As an external attribute on a trait implementation block.

Notably, the `gpu` attribute may currently not appear on `union` items.

### Rules for `struct` items marked with the `gpu` attribute

If a `struct` is marked with the `gpu` attribute, then all of the struct's fields must be of [GPU-compatible types](#gpu-compatible-types). 

If any type bounds are declared, either directly on the struct's generic type parameters or as part of a `where` clause, 
then all traits referenced by such bounds must be [GPU-compatible traits](#gpu-compatible-traits).

The struct declaration may not be recursive. None of the fields may reference the struct type itself, either directly or
transitively as part of the field type's type declaration.

Examples:

```rust
// A valid regular struct
#[gpu]
struct Foo<'a, T, U> {
    a: T, // Wholly abstract types are always GPU-compatible
    b: &'a U, // References are GPU-compatible if the referenced type is GPU-compatible
    c: u32, // `u32` is one of the whitelisted types in Rust's `core` library
}

// Or as a tuple struct
#[gpu]
struct Bar<'a, T, U>(T, &'a U, u32);

// Fieldless unit-like structs are also valid
#[gpu]
struct Baz;

// A recursive struct declaration is *not* valid
#[gpu]
struct Qux<'a> {
    next: Option<&'a Qux>
}
```

### Rules for `enum` items marked with the `gpu` attribute

If an `enum` item is marked with the `gpu` attribute, then all of the enum's variants must be GPU-compatible. A struct 
or tuple variant is GPU-compatible, if all of its fields are of [GPU-compatible types](#gpu-compatible-types). A 
fieldless variant is always GPU-compatible. 

If any type bounds are declared, either directly on the struct's generic type parameters or as part of a `where` clause,
then all traits referenced by such bounds must be [GPU-compatible traits](#gpu-compatible-traits).

The enum declaration may not be recursive. None of the variant fields may reference the enum type itself, either 
directly or transitively as part of the field type's type declaration.

Enums marked with the `gpu` attribute may declare a `#[repr(...)]` attribute, but if a primitive representation is
declared (e.g., `#[repr(i8)`, `#[repr(C, i8)]`), then only the following primitive representations are valid: `u8`, 
`u16`, `u32`, `usize`,`i8`, `i16`, `i32`, and `isize`.

Examples:

```rust
#[gpu]
enum Foo<'a, T, U> {
    StructVariant {
        a: T,
        b: &'a U,
        c: u32,
    },
    TupleVariant(U, u32),
    FieldlessVariant,
}

#[gpu]
#[repr(u8)]
enum Bar {
    A = 1,
    B = 2,
    C = 4,
}
```

### Rules for `fn` items marked with the `gpu` attribute

A `fn` item marked with the `gpu` attribute must have a both a [GPU-compatible function signature](#gpu-compatible-function-signatures)
and a [GPU-compatible function implementation](#gpu-compatible-function-implementations). This applies both to 
standalone `fn` items and associated `fn` items that are part of an inherent implementation block.

### Rules for `trait` items marked with the `gpu` attribute

If a trait item marked with the `gpu` attribute declares any type bounds on itself (supertraits), on generic type 
parameters, or as part of a `where` clause, then all traits referenced by these type bounds must be 
[GPU-compatible traits](#gpu-compatible-traits).

If a trait declares any associated constants, then the types of such constants must be [GPU-compatible types](#gpu-compatible-types).

If a trait declares any associated types, then any traits referenced bounds on these types must be
[GPU-compatible traits](#gpu-compatible-traits). If an associated type provides a default type, then the default type
must be a [GPU-compatible type](#gpu-compatible-types).

If a trait declares any associated `fn` items, then their signatures must be [GPU-compatible function signatures](#gpu-compatible-function-signatures). 
If an associated `fn` item provides a default implementation, then this implementation must be a 
[GPU-compatible function implementation](#gpu-compatible-function-implementations).

### Rules for trait implementation items marked with the `gpu` attribute

The trait implemented by an implementation block marked with the `gpu` attribute must be a [GPU-compatible trait](#gpu-compatible-traits).
The type the trait is implemented on must be a [GPU-compatible type](#gpu-compatible-types). If the implementation
declares any type bounds on generic type parameters, or as part of a `where` clause, then all traits referenced by these 
type bounds must be [GPU-compatible traits](#gpu-compatible-traits).

If the implementation block declares concrete types for the trait's associated types, then these types must be 
[GPU-compatible types](#gpu-compatible-types).

If the implementation block declares implementations for the trait's associated `fn` items, then these implementations 
must be [GPU-compatible function implementations](#gpu-compatible-function-implementations).

## GPU-compatible types

The following primitive types are GPU-compatible:

- [i32](https://doc.rust-lang.org/core/primitive.i32.html)
- [u32](https://doc.rust-lang.org/core/primitive.u32.html)
- [f32](https://doc.rust-lang.org/core/primitive.f32.html)
- [bool](https://doc.rust-lang.org/core/primitive.bool.html)
- [usize](https://doc.rust-lang.org/core/primitive.usize.html)
- [isize](https://doc.rust-lang.org/core/primitive.isize.html)
- [Reference](https://doc.rust-lang.org/core/primitive.reference.html) types `&T` and `&mut T` where `T` is
  GPU-compatible.
- [Array](https://doc.rust-lang.org/core/primitive.array.html) types `[T; N]` where `T` is GPU-compatible.
- [Slice](https://doc.rust-lang.org/core/primitive.slice.html) types `[T]` where `T` is GPU-compatible.
- [Tuple](https://doc.rust-lang.org/core/primitive.tuple.html) types `(T_0, T_1, ..., T_N)` where `T_0`, `T_1`, ...,
  `T_N` are GPU-compatible, including the `()` unit type.
- The [!](https://doc.rust-lang.org/core/primitive.never.html) never type.

Type parameters that have not yet been concretized (e.g. `T` in `Option<T>` or in `impl<T> Borrow for T`), are always 
GPU-compatible.

Rust creates unaddressable types for function items (including those resulting from trait implementations), closures,
and constructors for tuple-like structs and enum variants. A function item type is GPU-compatible if the function it
identifies is a [GPU-compatible function](#gpu-compatible-functions). A closure type is GPU-compatible if all of the
closure's captured values are of GPU-compatible types. A tuple-like struct constructor is GPU-compatible if the struct
it identifies is a GPU-compatible type. A tuple-like enum variant constructor is GPU-compatible if the enum it belongs
to is a GPU-compatible type.

Struct types are GPU-compatible if their declaration is marked with the `gpu` attribute, or they are defined inside a
[shader module](#shader-modules) and follow the [rules for structs marked with the `gpu` attribute](#rules-for-struct-items-marked-with-the-gpu-attribute). 

Enum types are GPU-compatible if their declaration is marked with the `gpu` attribute, or they are defined inside a 
[shader module](#shader-modules) and follow the [rules for enums marked with the `gpu` attribute](#rules-for-enum-items-marked-with-the-gpu-attribute).

Additionally, there are several struct and enum types in Rust's [core](https://doc.rust-lang.org/core/) library that are considered GPU-compatible. 
Since we cannot annotate items in `core` with `gpu` attributes, we instead maintain an [explicit whitelist](TODO) of 
GPU-compatible struct and enum types in core.

Some notable types on the whitelist:

- [Option](https://doc.rust-lang.org/core/option/enum.Option.html).
- [Result](https://doc.rust-lang.org/core/result/enum.Result.html).

If a struct or enum types is parameterized by generic type parameters, and the struct or enum declaration is either
marked with the `gpu` attribute or whitelisted in [core](https://doc.rust-lang.org/core/), then a (partial) 
concretization of the parameterized type is GPU-compatible if all concretized type parameters are GPU-compatible.

Some notable types that are *not* GPU-compatible:

- Union types.
- Trait object types (`dyn Trait`).
- Integer types that are not 32 bits wide (e.g., [`i64`](https://doc.rust-lang.org/core/primitive.i64.html), 
  [`u8`](https://doc.rust-lang.org/core/primitive.u8.html)).
- Floating-point types that are not 32 bits wide (e.g., [`f64`](https://doc.rust-lang.org/core/primitive.f64.html)).
- [Pointer](https://doc.rust-lang.org/core/primitive.pointer.html) types `*const T` and `*mut T`.
- [char](https://doc.rust-lang.org/core/primitive.char.html).
- [str](https://doc.rust-lang.org/core/primitive.str.html).
- [fn](https://doc.rust-lang.org/core/primitive.fn.html) function pointer types.

## GPU-compatible functions

The following are GPU-compatible functions:

- Functions declared by function items marked with the `gpu` attribute.
- Functions declared by associated function items that resulted from [GPU-compatible trait implementations](#gpu-compatible-trait-implementations).

Additionally, there are several functions and methods in Rust's [core](https://doc.rust-lang.org/core/) library that
are considered GPU-compatible. Since we cannot annotate items in `core` with `gpu` attributes, we instead maintain an 
[explicit whitelist](TODO) of GPU-compatible functions and methods in core.

## GPU-compatible traits

A GPU-compatible trait is trait that is marked with the `gpu` attribute. 

Additionally, there are several traits in Rust's [core](https://doc.rust-lang.org/core/) library that are considered 
GPU-compatible. Since we cannot annotate items in `core` with `gpu` attributes, we instead maintain an 
[explicit whitelist](TODO) of GPU-compatible traits in core.

## GPU-compatible trait implementations

A trait implementation is GPU-compatible if it originates from a trait implementation block marked with a `gpu`
attribute. 

Additionally, any implementation of a [GPU-compatible trait](#gpu-compatible-traits) in the Rust [core](https://doc.rust-lang.org/core/) 
library (see the [core trait whitelist](TODO)) on a [GPU-compatible type](#gpu-compatible-types), is a GPU-compatible 
trait implementation. Note that since type parameters are always considered GPU-compatible, this includes blanket
implementations like `impl<T> Borrow<T> for T`.

## GPU-compatible function signatures

All concrete types referenced by GPU-compatible function signatures (argument types, return type) must be 
[GPU-compatible types](#gpu-compatible-types). If a GPU-compatible function signature declares any type bounds, on generic type 
parameters, as part of a `where` clause, or through `impl Trait` argument/return types, then all traits referenced by 
these type bounds must be [GPU-compatible traits](#gpu-compatible-traits).

If the signature is part of an inherent implementation block and references the `Self` type (explicitly or implicitly
as part of a `self` argument), then the `Self` type must be a [GPU-compatible type](#gpu-compatible-types). If the
implementation block declares any type bounds on the `Self` type, then all traits referenced by these type bounds must
be [GPU-compatible traits](#gpu-compatible-traits). If the signature references any generic type parameters declared by
the implementation block, then all traits referenced by these type bounds must be [GPU-compatible traits](#gpu-compatible-traits).

A GPU-compatible function signature may not declare `async` or `extern` qualifiers.

## GPU-compatible function implementations

GPU-compatible function implementations are subject to the following restrictions:

- All expressions must evaluate to a value of a [GPU-compatible type](#gpu-compatible-types). This does not pertain only
  to top-level expressions in statements, but also all sub-expressions.
- A block expression may not be qualified with `async`.
- For closure expressions:
  - A closure expression may not be qualified with `async`.
  - If a closure expression has arguments, their types (explicit or inferred) must be [GPU-compatible types](#gpu-compatible-types).
  - A closure expression's body (whether a block or a single expression) must also follow the constraints for 
    GPU-compatible function implementations.
- For function call expressions:
  - The callee must be a [GPU-compatible function](#gpu-compatible-functions).
  - If the callee's function declaration specified type bounds for a call argument, then for each trait bound, the type 
    of the provided argument value must implement the trait (as per the regular Rust rules), and the resolved trait 
    implementation must be a [GPU-compatible trait implementation](#gpu-compatible-trait-implementations).
- For method call expressions:
  - If the callee resolves to a trait method, then the trait's implementation on the receiver type must be a 
    [GPU-compatible trait implementation](#gpu-compatible-trait-implementations).
  - If the callee resolves to an inherent method, then the method must be a [GPU-compatible function](#gpu-compatible-functions).
  - If the callee's function declaration specified type bounds for a call argument, then for each trait bound, the type 
    of the provided argument value must implement the trait (as per the regular Rust rules), and the resolved trait 
    implementation must be a [GPU-compatible trait implementation](#gpu-compatible-trait-implementations).
- Expressions may not read from or write to `static` items, unless the `static` item is a [resource static](TODO) or
  [workgroup-shared static](TODO).
- The function implementation may not contain recursive calls. No function or method call expression may resolve their
  callee to the same function implementation as the current implementation. If a function or method call expression 
  resolves their callee to a different function implementation, then this implementation may not transitively contain 
  function or method call expressions that resolve their callee to the current function implementation. Note that the 
  actual reachability of a recursive call is not relevant: a recursive call expression that can be statically proven to 
  be unreachable is still not allowed.
- The function implementation may not call [shader module entry-point functions](#entry-point-functions).

## Shader modules

Shader modules describe self-contained units of GPU code. They may provide "entry-point functions" that GPU runtimes may
select to use as programmable shader pipeline stages, such as "compute" stages, "vertex" stages, and "fragment" stages.
They also describe shader inputs and outputs, declare bindings to resources such as buffers and textures, and may 
declare workgroup-shared variables.

RISL uses a Rust `mod` item with a `#[shader_module]` attribute to describe a shader module. This attribute is backed by
the `risl::shader::shader_module` attribute macro, available in the `risl` crate. You may either use the fully qualified 
path (`#[risl::shader::shader_module]`) or import the macro with a use statement (`use risl::shader::shader_module;`) 
and use it as `#[shader_module]`. The `risl` crate also provides a `prelude` module that is meant to be glob-imported 
(`use risl::prelude::*;`), which re-exports the `shader_module` attribute macro and other useful items. The examples in 
this document will use the `#[shader_module]` syntax rather than the fully qualified path, and assume that the macro was 
imported, either separately or as part of the RISL prelude. This document will use "shader module" as shorthand for a
`mod` item marked with the `shader_module` attribute.

An example of a simple shader module with a "compute" entry-point:

```rust
#[shader_module]
mod square_values {
    use risl::prelude::*;
    
    #[resource(group = 0, binding = 0)]
    static VALUES: StorageMut<[u32]>;

    #[compute]
    #[workgroup_size(x = 265, y = 1, z = 1)]
    fn main(#[builtin(global_invocation_index)] index: u32) {
        unsafe {
            // SAFETY: each GPU thread will access a unique value (or no value if the index is out of bounds)            
            if let Some(value) = VALUES.as_mut_unchecked().get_mut(index as usize) {
                *value *= *value;
            }
        }
    }
}
```

### General restrictions on `mod` item with the `shader_module` attribute

Other `mod` items nested inside a shader module, at any level of nesting, may not themselves be marked with a 
`shader_module` attribute.

Shader modules may not contain `union` items, whether directly in the module or in nested modules.

Shader modules may not contain `extern` block items, whether directly in the module or in nested modules.

`struct` items in a shader module, whether directly in the module or in nested modules, must always be GPU-compatible
and follow the [rules for `struct` items marked with the `gpu` attribute](#rules-for-struct-items-marked-with-the-gpu-attribute).
Since all structs in a shader module are implicitly GPU-compatible, they need not be marked with the `gpu` attribute.

`enum` items in a shader module, whether directly in the module or in nested modules, must always be GPU-compatible
and follow the [rules for `enum` items marked with the `gpu` attribute](#rules-for-enum-items-marked-with-the-gpu-attribute).
Since all enums in a shader module are implicitly GPU-compatible, they need not be marked with the `gpu` attribute.

Standalone `fn` items and associated `fn` items in inherent implementation blocks, must always be GPU-compatible and 
follow the [rules for `fn` items marked with the `gpu` attribute](#rules-for-fn-items-marked-with-the-gpu-attribute).
Since all standalone `fn` items and associated `fn` items in inherent implementation blocks are implicitly 
GPU-compatible, they need not be marked with the `gpu` attribute.

`trait` items in a shader module, whether directly in the module or in nested modules, must always be GPU-compatible
and follow the [rules for `trait` items marked with the `gpu` attribute](#rules-for-trait-items-marked-with-the-gpu-attribute).
Since all traits in a shader module are implicitly GPU-compatible, they need not be marked with the `gpu` attribute.

Trait implementation items in a shader module, whether directly in the module or in nested modules, must always be 
GPU-compatible and follow the [rules for trait implementation items marked with the `gpu` attribute](#rules-for-trait-implementation-items-marked-with-the-gpu-attribute).
Since all trait implementation items in a shader module are implicitly GPU-compatible, they need not be marked with the 
`gpu` attribute.

All `const` items in a shader module, whether directly in the module or in nested modules, must always be of a 
[GPU-compatible type](#gpu-compatible-types).

All `type` alias items in a shader module, whether directly in the module or in nested modules, must always be of a 
[GPU-compatible type](#gpu-compatible-types).

### Visibility restrictions on items inside a shader module

All items in a `mod` item with the `shader_module` attribute must be private to that module; items in the shader module 
may not have a `pub` visibility qualifier, except `pub(self)` or an equivalent visibility (e.g., `pub(in path)` where 
the path evaluates to the path of the shader module itself). `mod` items nested directly in the shader module `mod` must 
themselves observe the private visibility restriction, but items inside such nested modules have no visibility 
restrictions.

These visibility restrictions exists because accessing the `static` items inside a shader module is only sound from
within that same shader module, as their values are initialized by the GPU runtime. They must never be accessed by code 
in other shader modules or by regular CPU-based Rust code, directly or indirectly (for example, by calling a function 
inside the shader module that accesses such a `static` item). 

Since RISL is designed to also compile on a regular Rust compiler that does not enforce these visibility rules, we use a 
fallback mechanism to preserve soundness: when not compiled by the RISL compiler, the `shader_module` macro will replace 
the `mod` item it decorates with an empty `mod` item. Additionally, when not compiled with the RISL compiler, the 
`resource` and `workgroup_shared` macros will emit a compiler error to ensure that they are not used outside a shader 
module. 

### Entry-point functions

A shader module may declare zero or more entry-point functions. Entry-point functions must always be standalone
functions, and must be direct children of a shader module `mod` (not nested modules). Entry-point functions may never 
be parameterized (no lifetime parameters, no type parameters, and no const parameters).

RISL currently supports three kinds of entry-point functions:

- Compute entry-point functions
- Vertex entry-point functions
- Fragment entry-point functions

All arguments of an entry-point must either be:

- Marked with a shader-IO binding attribute. The exact shader-IO binding attributes available depend on the kind of 
  entry-point function. Refer to the sections below for details on the specific shader-IO binding attributes available 
  for each kind of entry-point function.
- A struct type argument, where the type identifies a struct declaration marked with the [shader_io](#the-shader_io-attribute) 
  attribute. Each of the struct's fields must be marked with one of the shader-IO binding attributes available for the 
  entry-point kind's arguments (as listed in the entry-point specific sections below).
- A "context argument" of a "context type". Each entry-point kind has a specific corresponding context type. Certain
  functions may only be available inside certain shader contexts. Such functions typically require a context value as
  one of their call arguments, as proof that they are indeed called in an appropriate shader context. See the 
  entry-point specific sections below for details on each entry-point kind's context type.

The full list of an entry-point's shader-IO argument bindings, as collected from all arguments directly marked with a 
shader-IO binding attribute, and from all fields of [shader_io](#the-shader_io-attribute) of all struct type arguments, 
must not contain duplicate bindings: 

- Each [builtin](#the-builtin-attribute) identifier may only occur once.
- Each [location](#the-location-attribute) identifier may only occur once, unless a [blend_src](#the-blend_src-attribute)
  modifier is also specified for the binding to enable dual-source blending. In the latter case, the same location must 
  occur exactly twice: once modified with `#[blend_src(0)]`, and once modified with `#[blend_src(1)]`.

If the entry-point function specifies a return type, then this return type must identify a struct declaration marked 
with the `shader_io` attribute. Each of the struct's fields must be marked with one of the shader-IO binding attributes 
available for the entry-point kind's return values (as listed in the entry-point specific sections below).

#### Shader-IO binding attributes

Entry-point functions are invoked by the GPU runtime. As such, it is the runtime that provides the entry-point's input 
arguments, and it is the runtime that uses the entry-point's return value. RISL uses the following main attributes to 
configure this interaction with the runtime:

- [builtin](#the-builtin-attribute)
- [location](#the-location-attribute)

These attributes may appear in two places:

- As attributes on the input arguments of an entry-point function.
- As attributes on the fields of a struct marked with the [shader_io](#the-shader_io-attribute) attribute.

Additionally, there are three modifier attributes that may be used to modify the behavior of a [builtin](#the-builtin-attribute)
or [location](#the-location-attribute) attribute:

- [invariant](#the-invariant-attribute)
- [interpolate](#the-interpolate-attribute)
- [blend_src](#the-blend_src-attribute)

Such modifier attributes may only appear in conjunction with a [builtin](#the-builtin-attribute) or [location](#the-location-attribute) 
attribute.

An entry-point argument and a struct field may not declare more than one shader-IO binding attribute.

Since neither function arguments nor struct fields are valid places for attribute macros, these attributes are not
directly backed by their own attribute macros. Instead, when placed on entry-point functions, these attributes are
handled as part of the attribute macro that declares the entry-point (e.g., `#[compute]`, `#[vertex]`, `#[fragment]`).
When placed on struct fields, these attributes are handled as part of the [shader_io](#the-shader_io-attribute) 
attribute macro.

##### The `shader_io` attribute

The `shader_io` attribute is used to mark a struct for which the fields act as shader-IO bindings. This attribute is
backed by the `risl::shader::shader_io` attribute macro. The `risl::prelude` module re-exports this attribute macro.

If a struct is marked with the `shader_io` attribute, then all of its fields must be marked with 
[shader-IO binding attributes](#shader-io-binding-attributes). The `shader_io` attribute macro primarily exists to
facilitate such attributes on struct fields, as struct fields are not themselves valid places for attribute macros; the
field attributes are handled as part of the `shader_io` attribute macro.

##### The `builtin` attribute

The `builtin` attribute configures shader-IO bindings for which the meaning is predefined by the GPU runtime. This 
attribute is parameterized by a single builtin name token, for example: `#[builtin(global_invocation_id)]`.

RISL is designed for WebGPU and WebGPU-like runtimes. As such, the builtin names supported by RISL follow the semantics 
of their counterparts in the [WGSL specification](https://www.w3.org/TR/WGSL/#builtin-inputs-outputs):

- [vertex_index](https://www.w3.org/TR/WGSL/#built-in-values-vertex_index)
- [instance_index](https://www.w3.org/TR/WGSL/#built-in-values-instance_index)
- [position](https://www.w3.org/TR/WGSL/#built-in-values-position)
- [front_facing](https://www.w3.org/TR/WGSL/#built-in-values-front_facing)
- [frag_depth](https://www.w3.org/TR/WGSL/#built-in-values-frag_depth)
- [sample_index](https://www.w3.org/TR/WGSL/#built-in-values-sample_index)
- [sample_mask](https://www.w3.org/TR/WGSL/#built-in-values-sample_mask)
- [local_invocation_id](https://www.w3.org/TR/WGSL/#built-in-values-local_invocation_id)
- [local_invocation_index](https://www.w3.org/TR/WGSL/#built-in-values-local_invocation_index)
- [global_invocation_id](https://www.w3.org/TR/WGSL/#built-in-values-global_invocation_id)
- [global_invocation_index](https://www.w3.org/TR/WGSL/#built-in-values-global_invocation_index)
- [workgroup_id](https://www.w3.org/TR/WGSL/#built-in-values-workgroup_id)
- [workgroup_index](https://www.w3.org/TR/WGSL/#built-in-values-workgroup_index)
- [num_workgroups](https://www.w3.org/TR/WGSL/#built-in-values-num_workgroups)

Note that not all builtin names are valid for all entry-point kinds. Refer to the specific entry-point sections below 
for details on which builtin values they allow as their inputs and outputs.

##### The `location` attribute

The `location` attribute configures user-defined shader-IO bindings. Such bindings don't have a precise runtime-defined 
meaning; their meaning and the source or destination of the data bound to location bindings is configurable by the 
runtime user. 

The `location` attribute is parameterized by a single identifier that must be an unsigned integer literal, for example: 
`#[location(0)]`.

If a `location` attribute is added to an entry-point argument or a [shader_io](#the-shader_io-attribute) struct field,
then the type of the argument or field must be one of the following:

- `u32`
- `i32`
- `f32`
- `risl::vector::vec2_u32`
- `risl::vector::vec2_i32`
- `risl::vector::vec2_f32`
- `risl::vector::vec3_u32`
- `risl::vector::vec3_i32`
- `risl::vector::vec3_f32`
- `risl::vector::vec4_u32`
- `risl::vector::vec4_i32`
- `risl::vector::vec4_f32`

Note that the vector types are also re-exported by `risl::prelude`.

The `location` attribute is only allowed on the inputs and outputs for [vertex entry-points](#vertex-entry-point-functions)
and [fragment entry-points](#fragment-entry-point-functions).

If a `location` attribute is specified on a vertex entry-point output, or a fragment entry-point input, and the type of 
the output/input value is a scalar integer type or a vector integer type, then the `location` attribute must be 
accompanied by an [interpolate](#the-interpolate-attribute) modifier attribute, and it must specify a `flat` 
interpolation type.

If a `location` attribute is specified on a vertex entry-point output, or a fragment entry-point input, and the type of 
the output/input value is a scalar floating-point type or a vector floating-point type, then an [interpolate](#the-interpolate-attribute) 
modifier attribute is optional. If not specified, the interpolation type defaults to `perspective` and the sampling mode 
defaults to `center`.

##### The `invariant` attribute

The `invariant` attribute is a modifier for a [builtin](#the-builtin-attribute) attribute, where the builtin name
parameter is [position](https://www.w3.org/TR/WGSL/#built-in-values-position). As such, it may only appear on an
entry-point argument or struct field that is also marked with `#[builtin(position)]`.

The `invariant` attribute does not take any parameters.

It follows the semantics of its counterpart in the WGSL specification: [the WGSL `invariant` attribute](https://www.w3.org/TR/WGSL/#invariant-attr).

##### The `interpolate` attribute

The `interpolate` attribute is a modifier for the [location](#the-location-attribute) attribute. As such, it may only 
appear on entry-point arguments or struct fields that are also marked with the `location` attribute.

The `interpolate` attribute may take one or two parameters. The first parameter must be specified and must be a name 
token identifying the "interpolation type". As RISL is designed for WebGPU and WebGPU-like runtimes, the interpolation
types supported by RISL follow the semantics of their counterparts in the [WGSL specification](https://www.w3.org/TR/WGSL/#interpolation-type-name-token):

- [perspective](https://www.w3.org/TR/WGSL/#interpolation-type-perspective)
- [linear](https://www.w3.org/TR/WGSL/#interpolation-type-linear)
- [flat](https://www.w3.org/TR/WGSL/#interpolation-type-flat)

The second parameter is optional. If specified, it must be a name token identifying the "sampling mode". As RISL is 
designed for WebGPU and WebGPU-like runtimes, the sampling modes supported by RISL follow the semantics of their 
counterparts in the [WGSL specification](https://www.w3.org/TR/WGSL/#sampling-mode-name-token):

- [center](https://www.w3.org/TR/WGSL/#interpolation-sampling-center)
- [centroid](https://www.w3.org/TR/WGSL/#interpolation-sampling-centroid)
- [sample](https://www.w3.org/TR/WGSL/#interpolation-sampling-sample)
- [first](https://www.w3.org/TR/WGSL/#interpolation-sampling-first)
- [either](https://www.w3.org/TR/WGSL/#interpolation-sampling-either)

If the interpolation type is `perspective` or `linear`, then:

- If a sampling mode is specified, it must be `center`, `centroid`, or `sample`. 
- If no sampling mode is specified, it defaults to `center`.

If the interpolation type is `flat`, then:

- If a sampling mode is specified, it must be `first` or `either.
- If no sampling mode is specified, it defaults to `first`.

Examples:

```rust
use risl::prelude::*;

#[shader_io]
struct Outputs {
    #[location(0)]
    #[interpolate(linear)] // The sampling mode defaults to `center`
    normal: vec3_f32,
    
    #[location(1)]
    #[interpolate(flat, first)]
    color: vec4_f32,
}
```

##### The `blend_src` attribute

The `blend_src` attribute is a modifier for the [location](#the-location-attribute) attribute. As such, it may only
appear on entry-point arguments or struct fields that are also marked with the `location` attribute.

The `blend_src` attribute is parameterized by one parameter, which must be either the `0` literal or the `1` literal, 
for example: `#[blend_src(0)]`.

It follows the semantics of its counterpart in the WGSL specification: [the WGSL `blend_src` attribute](https://www.w3.org/TR/WGSL/#blend-src-attr).

#### Compute entry-point functions

A compute entry-point function is marked with a `#[compute]` attribute, backed by the `risl::shader::compute` attribute 
macro. The `risl::prelude` module re-exports this attribute macro.

Compute entry-point arguments may use the following variants of the [builtin](#the-builtin-attribute) binding attribute:

- `local_invocation_id`
- `local_invocation_index`
- `global_invocation_id`
- `global_invocation_index`
- `workgroup_id`
- `workgroup_index`
- `num_workgroups`

Compute entry-points may not use the [location](#the-location-attribute) binding attribute.

A compute entry-point may not specify a return type.

The corresponding context type for compute entry-points is `risl::context::ComputeContext`.

A compute entry-point function marked with the `compute` attribute may additionally declare a `workgroup_size` 
attribute. This attribute is backed by the `risl::shader::workgroup_size` attribute macro and re-exported by 
`risl::prelude`. It may be used to specify the workgroup dimensions for the compute dispatch. It takes three optional 
named `x`, `y`, and `z` parameters which, when specified, must be positive integer literals. If a parameter is omitted, 
it defaults to `1`. Omitting the `workgroup_size` attribute entirely, will result in all three workgroup dimensions 
defaulting to `1`.

Example:

```rust
use risl::prelude::*;

#[compute]
#[workgroup_size(x = 64)] // Equivalent to #[workgroup_size(x = 64, y = 1, z = 1)]
fn main() {
    
}
```

#### Vertex entry-point functions

A vertex entry-point function is marked with a `#[vertex]` attribute, backed by the `risl::shader::vertex` attribute 
macro. The `risl::prelude` module re-exports this attribute macro.

Vertex entry-point arguments may use the following variants of the [builtin](#the-builtin-attribute) binding attribute:

- `vertex_index`
- `instance_index`

Vertex entry-point arguments may also use the [location](#the-location-attribute) binding attribute. Location bindings 
for vertex entry-point arguments may not use the [interpolate](#the-interpolate-attribute) or [blend_src](#the-blend_src-attribute) 
modifiers.

A vertex entry-point must specify a return type and the return type must resolve to a struct declaration marked with
the [shader_io](#the-shader_io-attribute) attribute. One of this struct's fields must be marked with the `position` 
variant of the [builtin](#the-builtin-attribute) binding attribute. This struct may have one or more additional fields 
marked with the [location](#the-location-attribute) binding attribute. Such location bindings may use the 
[interpolate](#the-interpolate-attribute) modifier; they may not use the [blend_src](#the-blend_src-attribute) modifier.

#### Fragment entry-point functions

A fragment entry-point function is marked with a `#[fragment]` attribute, backed by the `risl::shader::fragment` 
attribute macro. The `risl::prelude` module re-exports this attribute macro.

Fragment entry-point arguments may use the following variants of the [builtin](#the-builtin-attribute) binding 
attribute:

- `position`
- `front_facing`
- `sample_index`
- `sample_mask`

Fragment entry-point arguments may also use the [location](#the-location-attribute) binding attribute. Location bindings 
for fragment entry-points may use the [interpolate](#the-interpolate-attribute) modifier; they may not use the 
[blend_src](#the-blend_src-attribute) modifier.

A fragment entry-point may specify a return type. If a return type is specified, it must identify a struct declaration 
marked with the [shader_io](#the-shader_io-attribute)  attribute. The fields of this struct may use the following 
variants of the [builtin](#the-builtin-attribute) binding attribute:

- `frag_depth`
- `sample_mask`

The fields of this struct may also use the [location](#the-location-attribute) binding attribute. Location bindings for 
the return value may use the [blend_src](#the-blend_src-attribute) modifier; they may not use the [interpolate](#the-interpolate-attribute) 
modifier.

### Shader module `static` items

Each `static` item declared in a shader module must be marked with exactly one of the following attributes:

- [resource](#the-resource-attribute)
- [workgroup_shared](#the-workgroup_shared-attribute)

Such `static` items may only occur directly in a shader module; nested modules may not contain any `static` items, at 
any level of nesting.

#### The `resource` attribute

The `resource` attribute marks `static` items in shader modules that represent data buffer, texture and image data
resources managed by the GPU runtime. It is backed by the `risl::resource::resource` attribute macro. The 
`risl::prelude` re-exports this attribute macro.

The `resource` attribute is parameterized by two named parameters: `group` and `binding`. Both parameters must be
specified with positive integer literals, for example: `#[resource(group = 1, binding = 0)]`. Within a shader module,
each `(group, binding)` combination must be unique.

A `static` item with the `resource` attribute must not specify an initializer value; instead, its value is initialized 
by the GPU runtime.

A `static` item with the `resource` attribute must specify one of the following types:

- `risl::resource::Uniform`
- `risl::resource::Storage`
- `risl::resource::StorageMut`
-  TODO: texture and image types

These types are re-exported by the `risl::prelude` module.

The `risl::resource::Uniform` type is parameterized by one type parameter. The concretization of this parameter must be 
a [Uniform-compatible type](#uniform-compatible-types).

The `risl::resource::Storage` type is parameterized by one type parameter. The concretization of this parameter must be 
a [Storage-compatible type](#storage-compatible-types).

The `risl::resource::StorageMut` type is parameterized by one type parameter. The concretization of this parameter must 
be a [StorageMut-compatible type](#storagemut-compatible-types).

Example:

```rust
use risl::prelude::*;

#[gpu]
struct Uniforms {
    rotation: mat4x4_f32,
    scale: f32,
}

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    static UNIFORMS: Uniform<Uniforms>;
    
    #[resource(group = 0, binding = 1)]
    static POINTS: Storage<[vec3_f32]>;
}
```

The `Uniform`, `Storage`, and `StorageMut` types provide an interface for accessing the data they represent. Refer to 
the API documentation for the `risl` crate for details.

#### The `workgroup_shared` attribute

The `resource` attribute marks `static` items in shader modules that represent memory shared by all threads in a 
workgroup. It is backed by the `risl::workgroup::workgroup_shared` attribute macro. The `risl::prelude` re-exports this 
attribute macro.

The `workgroup_shared` attribute is not parameterized.

A `static` item with the `workgroup_shared` attribute must not specify an initializer value; instead, its value is
zero-initialized by the GPU runtime.

A `static` item with the `workgroup_shared` attribute must specify the `risl::workgroup::Workgroup` type. This type is
re-exported by the `risl::prelude` module.

The `risl::workgroup::Workgroup` type is parameterized by one type parameter. The concretization of this parameter must
be a WorkgroupShared-compatible type.

Example:

```rust
use risl::prelude::*;

#[shader_module]
mod shader {
    #[workgroup_shared]
    static SHARED_DATA: Workgroup<[u32; 256]>;
}
```

The `Workgroup` type provides an interface for accessing the data it represents. Refer to the API documentation
for the `risl` crate for details.

#### Uniform-compatible types

The following are Uniform-compatible types:

- `u32`
- `i32`
- `f32`
- `risl::vector::vec2_u32`
- `risl::vector::vec2_i32`
- `risl::vector::vec2_f32`
- `risl::vector::vec3_u32`
- `risl::vector::vec3_i32`
- `risl::vector::vec3_f32`
- `risl::vector::vec4_u32`
- `risl::vector::vec4_i32`
- `risl::vector::vec4_f32`
- `risl::matrix::mat2x2_f32`
- `risl::matrix::mat2x3_f32`
- `risl::matrix::mat2x4_f32`
- `risl::matrix::mat3x2_f32`
- `risl::matrix::mat3x3_f32`
- `risl::matrix::mat3x4_f32`
- `risl::matrix::mat4x2_f32`
- `risl::matrix::mat4x3_f32`
- `risl::matrix::mat4x4_f32`
- An array type `[T; N]` where `T` is a Uniform-compatible type
- A tuple type whose fields are all Uniform-compatible types
- A struct type that is a [GPU-compatible type](#gpu-compatible-types) whose fields are all Uniform-compatible types

Some notable types that are *not* Uniform-compatible:

- `bool`
- `usize`
- `isize`
- Slice types `[T]`

#### Storage-compatible types

The following are Storage-compatible types:

- `u32`
- `i32`
- `f32`
- `risl::vector::vec2_u32`
- `risl::vector::vec2_i32`
- `risl::vector::vec2_f32`
- `risl::vector::vec3_u32`
- `risl::vector::vec3_i32`
- `risl::vector::vec3_f32`
- `risl::vector::vec4_u32`
- `risl::vector::vec4_i32`
- `risl::vector::vec4_f32`
- `risl::matrix::mat2x2_f32`
- `risl::matrix::mat2x3_f32`
- `risl::matrix::mat2x4_f32`
- `risl::matrix::mat3x2_f32`
- `risl::matrix::mat3x3_f32`
- `risl::matrix::mat3x4_f32`
- `risl::matrix::mat4x2_f32`
- `risl::matrix::mat4x3_f32`
- `risl::matrix::mat4x4_f32`
- An array type `[T; N]` where `T` is a Storage-compatible type
- A slice type `[T]` where `T` is a Storage-compatible type
- A tuple type whose fields are all Storage-compatible types
- A struct type that is a [GPU-compatible type](#gpu-compatible-types) whose fields are all Storage-compatible types

Some notable types that are *not* Storage-compatible:

- `bool`
- `usize`
- `isize`

#### StorageMut-compatible types

The following are StorageMut-compatible types:

- `u32`
- `i32`
- `f32`
- `risl::vector::vec2_u32`
- `risl::vector::vec2_i32`
- `risl::vector::vec2_f32`
- `risl::vector::vec3_u32`
- `risl::vector::vec3_i32`
- `risl::vector::vec3_f32`
- `risl::vector::vec4_u32`
- `risl::vector::vec4_i32`
- `risl::vector::vec4_f32`
- `risl::matrix::mat2x2_f32`
- `risl::matrix::mat2x3_f32`
- `risl::matrix::mat2x4_f32`
- `risl::matrix::mat3x2_f32`
- `risl::matrix::mat3x3_f32`
- `risl::matrix::mat3x4_f32`
- `risl::matrix::mat4x2_f32`
- `risl::matrix::mat4x3_f32`
- `risl::matrix::mat4x4_f32`
- TODO: atomic types
- An array type `[T; N]` where `T` is a StorageMut-compatible type
- A slice type `[T]` where `T` is a StorageMut-compatible type
- A tuple type whose fields are all StorageMut-compatible types
- A struct type that is a [GPU-compatible type](#gpu-compatible-types) whose fields are all StorageMut-compatible types

Some notable types that are *not* StorageMut-compatible:

- `bool`
- `usize`
- `isize`

#### WorkgroupShared-compatible types

The following are WorkgroupShared-compatible types:

- `bool`
- `u32`
- `i32`
- `f32`
- `usize`
- `isize`
- `risl::vector::vec2_u32`
- `risl::vector::vec2_i32`
- `risl::vector::vec2_f32`
- `risl::vector::vec3_u32`
- `risl::vector::vec3_i32`
- `risl::vector::vec3_f32`
- `risl::vector::vec4_u32`
- `risl::vector::vec4_i32`
- `risl::vector::vec4_f32`
- `risl::matrix::mat2x2_f32`
- `risl::matrix::mat2x3_f32`
- `risl::matrix::mat2x4_f32`
- `risl::matrix::mat3x2_f32`
- `risl::matrix::mat3x3_f32`
- `risl::matrix::mat3x4_f32`
- `risl::matrix::mat4x2_f32`
- `risl::matrix::mat4x3_f32`
- `risl::matrix::mat4x4_f32`
- TODO: atomic types
- An array type `[T; N]` where `T` is a WorkgroupShared-compatible type
- A tuple type whose fields are all WorkgroupShared-compatible types
- A struct type that is a [GPU-compatible type](#gpu-compatible-types) whose fields are all WorkgroupShared-compatible 
  types

Some notable types that are *not* WorkgroupShared-compatible:

- Slice types `[T]`

## Execution differences

### Integer evaluation

In regular Rust, basic integer operations may panic, for a variety of reasons. RISL code running on the GPU is not 
allowed to panic. The behavior of several integer operations is therefore modified when running on the GPU. In general, 
when evaluated on the GPU, these operations follow the behavior specified for their counterparts in the 
[WGSL Specification](https://www.w3.org/TR/WGSL/#arithmetic-expr).

If a GPU-compatible function marked with the `gpu` attribute is executed as CPU-side Rust code, then integer operations 
evaluate according to the regular Rust behavior, and the differences in behavior outlined in this section do not apply.

RISL’s non-panicking integer semantics apply to runtime evaluation. Invalid integer operations evaluated in a constant 
context (at compile-time) remain compilation errors. Rust’s default compile-time diagnostics for detectable arithmetic 
overflow and unconditional panics also remain enabled.

#### Arithmetic overflow

For regular CPU-side Rust code, addition, subtraction, multiplication and negation may panic on under- or overflow, 
depending on the value of the `overflow-checks` Rust compiler flag (this flag is enabled by default when compiling Rust 
in `debug` mode, and disabled by default when compiling Rust in `release` mode): if `overflow-checks` is enabled, then 
these operations will panic on under- or overflow, otherwise these operations will use wrapping arithmetic.

GPU-compatible code running on the GPU will always use wrapping arithmetic for the evaluation of these operations,
regardless of the value of the `overflow-checks` Rust compiler flag.

#### Exceptional division and remainder results

For regular CPU-side Rust code, division by `0` (as in `a / 0`) will always panic. In GPU-compatible code running on the
GPU, this will produce the left-hand-side operand as the result (`a`).

For regular CPU-side Rust code, dividing the minimum signed integer value `MIN` by `-1` (as in `MIN / -1`), for any
signed integer type, will always panic. In GPU-compatible code running on the GPU, this will produce the minimum signed
integer value `MIN`.

For regular CPU-side Rust code, a remainder operation with a right-hand-side operand of `0` (as in `a % 0`) will always 
panic. In GPU-compatible code running on the GPU, this will produce `0`.

For regular CPU-side Rust code, a remainder operation where the left-hand-side operand is the minimum signed integer 
value `MIN` and the right-hand-side operand is `-1` (as in `MIN % -1`), for any signed integer type, will always panic. 
In GPU-compatible code running on the GPU, this will produce `0`.

#### Shift operations

For regular CPU-side Rust code, shift operations where the right-hand-side operand is negative, or greater than or equal 
to the number of bits in the left-hand-side operand (as in `a << b` or `a >> b`, where `b < 0` or `b >= bits(a)`), will 
panic if the `overflow-checks` Rust compiler flag is enabled (this flag is enabled by default when compiling Rust in 
`debug` mode, and disabled by default when compiling Rust in `release` mode).

In GPU-compatible code running on the GPU, the actual shift amount is the right-hand-side operand modulo the size in 
bits of the left-hand-side operand type (as in `a << (b mod bits(a))` or `a >> (b mod bits(a))`), regardless of the 
value of the `overflow-checks` Rust compiler flag. Note that "modulo" here refers to the mathematical modulus operation, 
not Rust's `%` operator which computes a remainder.

### Floating-point evaluation

When RISL code executes on the GPU, runtime floating-point evaluation follows the rules set out in the 
[Floating Point Evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation) section of the WGSL specification.
These rules are based on the [IEEE 754](https://ieeexplore.ieee.org/document/4610935) Standard for Floating-Point 
Arithmetic, but with relaxed guarantees reflecting the compromises made by GPUs, and with some additional guardrails for 
portability. Consequently, results are not guaranteed to be bit-for-bit identical across CPU and GPU execution, or 
across GPU implementations.

If a GPU-compatible function marked with the `gpu` attribute is executed as CPU-side Rust code, then floating-point 
operations evaluate according to the regular Rust behavior, and the differences in behavior outlined in this section do 
not apply.

The modified behavior of floating-point evaluation applies to runtime execution. Floating-point evaluation in a constant
context (at compile-time) follows Rust’s regular constant-evaluation rules.
