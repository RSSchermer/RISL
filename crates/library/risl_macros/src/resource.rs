use proc_macro::TokenStream;
use proc_macro2::Ident;
use quote::{quote, quote_spanned};
use syn::parse::{Parse, ParseStream, Parser};
use syn::spanned::Spanned;
use syn::{Attribute, LitInt, StaticMutability, Token, Type, Visibility, meta};

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_attribute_impl(attr.into(), item.into()).into()
}

fn expand_attribute_impl(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let mut group: Option<LitInt> = None;
    let mut binding: Option<LitInt> = None;

    let attr_parser = meta::parser(|meta| {
        if meta.path.is_ident("group") {
            group = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("binding") {
            binding = Some(meta.value()?.parse()?);
            Ok(())
        } else {
            Err(meta.error("unsupported property; expected `group` or `binding`"))
        }
    });

    if let Err(error) = attr_parser.parse2(attr) {
        return error.into_compile_error();
    }

    let Some(group) = group else {
        return quote! {
            compile_error!("the `resource` attribute requires a `group` property");
        };
    };

    let Some(binding) = binding else {
        return quote! {
            compile_error!("the `resource` attribute requires a `binding` property");
        };
    };

    let item = match syn::parse2::<BufferBoundStatic>(item) {
        Ok(item) => item,
        Err(error) => return error.into_compile_error(),
    };

    if matches!(item.mutability, StaticMutability::Mut(_)) {
        let span = item.mutability.span();

        return quote_spanned! { span =>
            compile_error!("a `static` with the `resource` attribute must be immutable");
        };
    }

    let BufferBoundStatic {
        attrs,
        vis,
        static_token,
        ident,
        colon_token,
        ty,
        semi_token,
        ..
    } = item;

    let cfg_attrs: Vec<_> = attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
        .collect();
    let ty_span = ty.span();
    let assert_resource = quote_spanned! { ty_span =>
        const _: () = {
            const fn assert_resource<T: risl::resource::Resource>() {}

            assert_resource::<#ty>();
        };
    };

    // We need to provide an initializer for the static to make rustc happy. Since we assert that
    // the `ty` is a `risl::resource::Resource` type, which is a sealed trait only implemented by a
    // known set of zero-sized types, we can safely call `core::mem::zeroed()` to do this, as these
    // are all zero-sized types. This way we don't have to expose some hidden unsafe initializer
    // functions for these types, as these types are never meant to be constructed.
    quote! {
        #[cfg(not(rislc))]
        #(#cfg_attrs)*
        compile_error!(
            "the `resource` attribute is only supported inside a shader module when compiling with \
            rustc"
        );

        #[cfg(rislc)]
        #[cfg_attr(rislc, rislc::resource(#group, #binding))]
        #(#attrs)*
        #vis #static_token #ident #colon_token #ty = unsafe { core::mem::zeroed() } #semi_token

        #[cfg(rislc)]
        #(#cfg_attrs)*
        #assert_resource
    }
}

pub struct BufferBoundStatic {
    attrs: Vec<Attribute>,
    vis: Visibility,
    static_token: Token![static],
    mutability: StaticMutability,
    ident: Ident,
    colon_token: Token![:],
    ty: Box<Type>,
    semi_token: Token![;],
}

impl Parse for BufferBoundStatic {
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

        Ok(BufferBoundStatic {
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
                        "a `static` with the `resource` attribute must not provide an initializer \
                        expression",
                    ));
                }

                input.parse()?
            },
        })
    }
}
