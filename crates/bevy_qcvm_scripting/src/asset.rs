//! `progs.dat` files as Bevy assets.

use std::sync::Arc;

use bevy_asset::{Asset, AssetLoader, Handle, LoadContext, io::Reader};
use bevy_ecs::component::Component;
use bevy_reflect::TypePath;

/// A compiled QuakeC program (a `progs.dat`).
#[derive(Asset, TypePath, Debug, Clone)]
pub struct QcProgs {
    /// The contents of the `progs.dat`.
    pub bytes: Arc<[u8]>,
}

impl QcProgs {
    /// A program from the contents of a `progs.dat`.
    pub fn new(bytes: impl Into<Arc<[u8]>>) -> Self {
        Self {
            bytes: bytes.into(),
        }
    }
}

/// The program that the VM of a worldspawn runs. When it is loaded (and whenever it changes), the
/// VM is loaded from it (see [`QcVmInstance`](crate::QcVmInstance)).
#[derive(Component, Debug, Clone)]
pub struct QcProgsHandle(pub Handle<QcProgs>);

/// Loads `.dat` files as [`QcProgs`].
#[derive(Default, TypePath)]
pub struct QcProgsLoader;

impl AssetLoader for QcProgsLoader {
    type Asset = QcProgs;
    type Settings = ();
    type Error = std::io::Error;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<QcProgs, std::io::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(QcProgs::new(bytes))
    }

    fn extensions(&self) -> &[&str] {
        &["dat"]
    }
}
