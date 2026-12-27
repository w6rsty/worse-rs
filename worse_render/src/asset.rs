use std::marker::PhantomData;

pub trait Asset {}

pub enum Handle<A: Asset> {
    id(u32, PhantomData<fn() -> A>),
}
