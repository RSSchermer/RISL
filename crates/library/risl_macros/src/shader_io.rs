use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Field, Item, Meta, Path, parse_macro_input};

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return quote! {
            compile_error!("the `shader_io` attribute does not accept any arguments");
        }
        .into();
    }

    let item = parse_macro_input!(item as Item);

    let Item::Struct(mut struct_decl) = item else {
        return quote! {
            compile_error!("the `shader_io` attribute can only be applied to `struct` items");
        }
        .into();
    };

    struct_decl.fields.iter_mut().for_each(adjust_field);

    quote! {
        #[cfg_attr(rislc, rislc::shader_io)]
        #struct_decl
    }
    .into()
}

fn adjust_field(field: &mut Field) {
    for attr in &mut field.attrs {
        if is_shader_io_path(attr.meta.path()) {
            let span = attr.span();

            adjust_meta(&mut attr.meta, span);
        }
    }
}

/// Wraps the meta in a `cfg_attr` outer meta and prepends the tool path.
///
/// For example:
///
/// ```pseudocode
/// location(0)
/// ```
///
/// Becomes:
///
/// ```pseudocode
/// cfg_attr(rislc, rislc::location(0))
/// ```
fn adjust_meta(meta: &mut Meta, span: Span) {
    *meta = syn::parse_quote_spanned!(span=> cfg_attr(rislc, rislc::#meta));
}

fn is_shader_io_path(path: &Path) -> bool {
    path.is_ident("location")
        || path.is_ident("builtin")
        || path.is_ident("invariant")
        || path.is_ident("interpolate")
        || path.is_ident("blend_src")
}
