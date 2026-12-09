//! Reuse of the JIT's compiled code between loads of the same `progs.dat`.

use std::{
    collections::VecDeque,
    fmt,
    hash::{DefaultHasher, Hash as _, Hasher as _},
    sync::Arc,
};

use bevy_ecs::resource::Resource;
use bevy_log::{debug, error};

/// The code that the JIT backend (see [`qcvm::Backend::Jit`]) compiled recently loaded
/// `progs.dat`s to, so that loading one again (e.g. when changing level) doesn't compile it again.
///
/// The scripting plugin adds this resource with [`QcCompileCache::DEFAULT_CAPACITY`]; insert one
/// before adding the plugin, or call [`QcCompileCache::set_capacity`], to keep more or fewer.
/// When it's full, the code that was used least recently is dropped, which frees it once no VM is
/// running it. VMs that use the interpreter never add anything to it.
///
/// Entries are found by the contents of the `progs.dat`, and code is only reused for a VM that it
/// was compiled for (see [`qcvm::QcVm::prepare_with`]): a VM with e.g. different options or host
/// globals compiles its own code (which then replaces the cached code).
#[derive(Resource, Clone)]
pub struct QcCompileCache(Arc<parking_lot::Mutex<CompileCacheInner>>);

struct CompileCacheInner {
    capacity: usize,
    /// By the hash of the `progs.dat` (see [`QcCompileCache::key`]), most recently used first.
    entries: VecDeque<(u64, qcvm::CompiledProgs)>,
}

impl Default for QcCompileCache {
    fn default() -> Self {
        Self::new(Self::DEFAULT_CAPACITY)
    }
}

impl fmt::Debug for QcCompileCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.0.lock();
        f.debug_struct("QcCompileCache")
            .field("capacity", &inner.capacity)
            .field("len", &inner.entries.len())
            .finish()
    }
}

impl QcCompileCache {
    /// The number of `progs.dat`s that are cached by default, which is enough for e.g. a server's
    /// `progs.dat` and a client's `csprogs.dat`.
    pub const DEFAULT_CAPACITY: usize = 4;

    /// A cache that keeps the code of up to `capacity` `progs.dat`s. With a capacity of 0, nothing
    /// is cached.
    pub fn new(capacity: usize) -> Self {
        Self(Arc::new(parking_lot::Mutex::new(CompileCacheInner {
            capacity,
            entries: VecDeque::new(),
        })))
    }

    /// The number of `progs.dat`s whose code is kept.
    pub fn capacity(&self) -> usize {
        self.0.lock().capacity
    }

    /// Sets the number of `progs.dat`s whose code is kept, dropping the least recently used code
    /// if there's more than that.
    pub fn set_capacity(&self, capacity: usize) {
        let mut inner = self.0.lock();
        inner.capacity = capacity;
        inner.entries.truncate(capacity);
    }

    /// The number of `progs.dat`s whose code is cached.
    pub fn len(&self) -> usize {
        self.0.lock().entries.len()
    }

    /// Whether no code is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The keys (see [`QcCompileCache::key`]) of the cached code, most recently used first.
    pub fn keys(&self) -> Vec<u64> {
        self.0.lock().entries.iter().map(|(key, _)| *key).collect()
    }

    /// Drops all of the cached code.
    pub fn clear(&self) {
        self.0.lock().entries.clear();
    }

    /// The key of a `progs.dat` with the contents `progs`. Collisions only mean that the code
    /// isn't reused, as [`qcvm::QcVm::prepare_with`] checks it.
    pub fn key(progs: &[u8]) -> u64 {
        let mut hasher = DefaultHasher::new();
        progs.hash(&mut hasher);
        hasher.finish()
    }

    /// The code cached for `key`, which is now the most recently used.
    pub fn get(&self, key: u64) -> Option<qcvm::CompiledProgs> {
        let mut inner = self.0.lock();
        let index = inner.entries.iter().position(|(k, _)| *k == key)?;
        let entry = inner.entries.remove(index)?;
        let code = entry.1.clone();
        inner.entries.push_front(entry);
        Some(code)
    }

    /// Caches `code` for `key`, replacing any code that is cached for it.
    pub fn insert(&self, key: u64, code: qcvm::CompiledProgs) {
        let mut inner = self.0.lock();
        inner.entries.retain(|(k, _)| *k != key);
        if inner.capacity > 0 {
            inner.entries.push_front((key, code));
            let capacity = inner.capacity;
            inner.entries.truncate(capacity);
        }
    }
}

/// Prepares `vm` to run (e.g. compiling it, for the JIT backend) once its host globals are known.
/// A failure is only logged here: every call into the VM returns the same error.
///
/// With a cache and the key of the `progs.dat`, cached code is reused if it can be, and the VM's
/// code is cached. Returns whether cached code was reused.
pub fn prepare_vm(vm: &qcvm::QcVm, cache: Option<(&QcCompileCache, u64)>) -> bool {
    let result = match cache.and_then(|(cache, key)| cache.get(key)) {
        Some(code) => vm.prepare_with(&code),
        None => vm.prepare().map(|()| false),
    };
    let reused = match result {
        Ok(reused) => reused,
        Err(e) => {
            error!("Failed to prepare QuakeC VM: {e:#}");
            return false;
        }
    };

    if reused {
        debug!("Reusing compiled QuakeC code");
    }
    if let (Some((cache, key)), Some(code)) = (cache, vm.compiled()) {
        cache.insert(key, code);
    }
    reused
}
