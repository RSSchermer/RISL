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
        Ok(WorkgroupSharedStatic {
            attrs: input.call(Attribute::parse_outer)?,
            vis: input.parse()?,
            static_token: input.parse()?,
            mutability: input.parse()?,
            ident: input.parse()?,
            colon_token: input.parse()?,
            ty: input.parse()?,
            semi_token: input.parse()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_host_use_and_gates_static() {
        let expanded = expand_attribute_impl(
            quote! {},
            quote! {
                #[doc = "Workgroup documentation"]
                #[cfg(all())]
                #[cfg_attr(any(), cfg(any()))]
                static VALUE: super::Workgroup;
            },
        );

        assert_eq!(
            expanded.to_string(),
            quote! {
                #[cfg(not(rislc))]
                #[cfg(all())]
                #[cfg_attr(any(), cfg(any()))]
                compile_error!("the `workgroup_shared` attribute is only supported inside a shader module when compiling with rustc");

                #[cfg(rislc)]
                #[cfg_attr(rislc, rislc::workgroup_shared)]
                #[doc = "Workgroup documentation"]
                #[cfg(all())]
                #[cfg_attr(any(), cfg(any()))]
                static VALUE: super::Workgroup = unsafe { core::mem::zeroed() };
            }
            .to_string()
        );
    }

    #[test]
    fn preserves_visibility() {
        for vis in [
            quote! {},
            quote! { pub },
            quote! { pub(self) },
            quote! { pub(super) },
            quote! { pub(crate) },
            quote! { pub(in crate::outer) },
        ] {
            let expanded =
                expand_attribute_impl(quote! {}, quote! { #vis static VALUE: Workgroup; });
            let file = syn::parse2::<syn::File>(expanded).unwrap();
            let static_vis = file.items.iter().find_map(|item| match item {
                syn::Item::Static(item) => Some(&item.vis),
                _ => None,
            });
            let static_vis = static_vis.expect("the RISL static must be preserved");

            assert_eq!(quote! { #static_vis }.to_string(), vis.to_string());
        }
    }

    #[test]
    fn preserves_validation() {
        for (attr, item, error) in [
            (
                quote! { unexpected },
                quote! { static VALUE: Workgroup; },
                "the `workgroup_shared` attribute does not accept any arguments",
            ),
            (
                quote! {},
                quote! { static mut VALUE: Workgroup; },
                "a `static` with the `workgroup_shared` attribute must be immutable",
            ),
        ] {
            assert_eq!(
                expand_attribute_impl(attr, item).to_string(),
                quote! { compile_error!(#error); }.to_string()
            );
        }
    }
}
