use proc_macro::TokenStream;
use proc_macro2::{Delimiter, Ident, TokenTree};
use quote::{quote, quote_spanned};
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::token::{Brace, Bracket, Paren};
use syn::{Attribute, MacroDelimiter, StaticMutability, Token, Type, Visibility};

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_attribute_impl(attr.into(), item.into()).into()
}

fn expand_attribute_impl(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    if !attr.is_empty() {
        return quote! {
            compile_error!("the `workgroup_shared` attribute does not accept any arguments");
        };
    }

    let item = match syn::parse2::<WorkgroupSharedStatic>(item) {
        Ok(item) => item,
        Err(error) => return error.into_compile_error(),
    };

    if matches!(item.mutability, StaticMutability::Mut(_)) {
        let span = item.mutability.span();

        return quote_spanned! { span =>
            compile_error!("a `static` with the `workgroup_shared` attribute must be immutable");
        };
    }

    let WorkgroupSharedStatic {
        attrs,
        vis,
        static_token,
        ident,
        colon_token,
        ty,
        semi_token,
        ..
    } = item;

    let cfg_attrs = attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"));

    quote! {
        #[cfg(not(rislc))]
        #(#cfg_attrs)*
        compile_error!("the `workgroup_shared` attribute is only supported inside a shader module when compiling with rustc");

        #[cfg(rislc)]
        #[cfg_attr(rislc, rislc::workgroup_shared)]
        #(#attrs)*
        #vis #static_token #ident #colon_token #ty = unsafe { core::mem::zeroed() } #semi_token
    }
}

pub struct WorkgroupSharedStatic {
    attrs: Vec<Attribute>,
    vis: Visibility,
    static_token: Token![static],
    mutability: StaticMutability,
    ident: Ident,
    colon_token: Token![:],
    ty: Box<Type>,
    semi_token: Token![;],
}

impl Parse for WorkgroupSharedStatic {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;

        for attr in &attrs {
            let path = attr.path();

            if path.segments.len() == 2
                && path.segments[0].ident == "rislc"
                && (path.segments[1].ident == "resource"
                    || path.segments[1].ident == "workgroup_shared")
            {
                return Err(syn::Error::new_spanned(
                    attr,
                    "a `static` must not have multiple `resource` or `workgroup_shared` attributes",
                ));
            }
        }

        Ok(WorkgroupSharedStatic {
            attrs,
            vis: input.parse()?,
            static_token: input.parse()?,
            mutability: input.parse()?,
            ident: input.parse()?,
            colon_token: input.parse()?,
            ty: input.parse()?,
            semi_token: {
                if input.peek(Token![=]) {
                    return Err(input.error(
                        "a `static` with the `workgroup_shared` attribute must not provide an \
                        initializer expression",
                    ));
                }

                input.parse()?
            },
        })
    }
}
