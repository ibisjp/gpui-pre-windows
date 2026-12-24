// Modified by ibis inc. for ibisOffice (2026-12-24, ibisOffice 0.8.13 ended while zooming a presentation of pictures): a texture the scene names and the atlas has not is left out of the frame (`gpui::gpu_memory::note_missing_texture`), not a panic.
// Modified by ibis inc. (ibisOffice K0120): a picture wider or taller than 128 px has a texture of its own, of its own size, freed when the picture goes;
// the graphics memory of the atlas is recorded by the region each tile takes, not by the whole texture.
use etagere::BucketedAtlasAllocator;
use parking_lot::Mutex;
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        ID3D11Device, ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
    },
    Dxgi::Common::*,
};

use gpui::{
    AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTextureList,
    AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size, point, size,
};

pub(crate) struct DirectXAtlas(Mutex<AtlasState<DirectXAtlasTextures>>);

struct DirectXAtlasTextures {
    device: ID3D11Device,
    device_context: ID3D11DeviceContext,
    monochrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    polychrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    subpixel_textures: AtlasTextureList<DirectXAtlasTexture>,
}

struct DirectXAtlasTexture {
    id: AtlasTextureId,
    bytes_per_pixel: u32,
    allocator: BucketedAtlasAllocator,
    texture: ID3D11Texture2D,
    view: [Option<ID3D11ShaderResourceView>; 1],
    live_atlas_keys: u32,
    /// A picture's own texture (K0120): the size of the picture, it holds that one picture and no other, and it is freed with it.
    dedicated: bool,
    /// The graphics memory each tile takes (its region: width x height x the bytes of a pixel), recorded for the application (issue #323, K0120), by the tile's id.
    leases: std::collections::HashMap<u32, gpui::gpu_memory::Lease>,
}

/// Pictures wider or taller than this many pixels have a texture of their own (K0120); smaller ones, glyphs and icons share the atlas.
const DEDICATED_ABOVE: i32 = 128;

fn is_dedicated(kind: AtlasTextureKind, size: Size<DevicePixels>) -> bool {
    kind == AtlasTextureKind::Polychrome && (size.width.0 > DEDICATED_ABOVE || size.height.0 > DEDICATED_ABOVE)
}

impl DirectXAtlas {
    pub(crate) fn new(device: &ID3D11Device, device_context: &ID3D11DeviceContext) -> Self {
        DirectXAtlas(Mutex::new(AtlasState::new(DirectXAtlasTextures {
            device: device.clone(),
            device_context: device_context.clone(),
            monochrome_textures: Default::default(),
            polychrome_textures: Default::default(),
            subpixel_textures: Default::default(),
        })))
    }

    pub(crate) fn get_texture_view(
        &self,
        id: AtlasTextureId,
    ) -> Option<[Option<ID3D11ShaderResourceView>; 1]> {
        let lock = self.0.lock();
        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &lock.backend.monochrome_textures,
            AtlasTextureKind::Polychrome => &lock.backend.polychrome_textures,
            AtlasTextureKind::Subpixel => &lock.backend.subpixel_textures,
        };
        let found = textures.textures.get(id.index as usize).and_then(|t| t.as_ref()).map(|t| t.view.clone());
        if found.is_none() {
            gpui::gpu_memory::note_missing_texture();
        }
        found
    }

    pub(crate) fn handle_device_lost(
        &self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
    ) {
        let mut lock = self.0.lock();
        lock.clear(|textures| {
            textures.device = device.clone();
            textures.device_context = device_context.clone();
            textures.monochrome_textures = AtlasTextureList::default();
            textures.polychrome_textures = AtlasTextureList::default();
            textures.subpixel_textures = AtlasTextureList::default();
        });
    }
}

impl PlatformAtlas for DirectXAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> anyhow::Result<
            Option<(Size<DevicePixels>, std::borrow::Cow<'a, [u8]>)>,
        >,
    ) -> anyhow::Result<Option<AtlasTile>> {
        self.0.lock().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.0.lock().remove(key);
    }
}

impl AtlasBackend for DirectXAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> anyhow::Result<AtlasTile> {
        let tile = self
            .allocate(size, kind)
            .ok_or_else(|| anyhow::anyhow!("failed to allocate"))?;
        let texture = self.texture(tile.texture_id);
        if texture.dedicated {
            texture.upload(&self.device_context, tile.bounds, bytes);
        } else {
            // The tile with its ring of transparent pixels (`TILE_GUTTER`), written whole: what a freed tile left there is cleared.
            let (padded, padded_bytes) = with_gutter(tile.bounds, bytes, texture.bytes_per_pixel as usize);
            texture.upload(&self.device_context, padded, &padded_bytes);
        }
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;

        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };

        let Some(texture_slot) = textures.textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.leases.remove(&tile.tile_id.0);
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                textures.free_list.push(texture.id.index as usize);
            } else {
                *texture_slot = Some(texture);
            }
        }
    }
}

impl DirectXAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
    ) -> Option<AtlasTile> {
        // A picture of its own texture is not put in a texture that is shared (K0120).
        let dedicated = is_dedicated(texture_kind, size);
        if !dedicated {
            let textures = match texture_kind {
                AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
                AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
                AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            };

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated)?;
        texture.allocate(size)
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
    ) -> Option<&mut DirectXAtlasTexture> {
        const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
            width: DevicePixels(1024),
            height: DevicePixels(1024),
        };
        // Max texture size for DirectX. See:
        // https://learn.microsoft.com/en-us/windows/win32/direct3d11/overviews-direct3d-11-resources-limits
        const MAX_ATLAS_SIZE: Size<DevicePixels> = Size {
            width: DevicePixels(16384),
            height: DevicePixels(16384),
        };
        // A shared texture is at least 1024 x 1024; a picture's own is the picture's size, as it is (K0120).
        let size = if dedicated { min_size.min(&MAX_ATLAS_SIZE) } else { min_size.min(&MAX_ATLAS_SIZE).max(&DEFAULT_ATLAS_SIZE) };
        let pixel_format;
        let bind_flag;
        let bytes_per_pixel;
        match kind {
            AtlasTextureKind::Monochrome => {
                pixel_format = DXGI_FORMAT_R8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 1;
            }
            AtlasTextureKind::Polychrome => {
                pixel_format = DXGI_FORMAT_B8G8R8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
            AtlasTextureKind::Subpixel => {
                pixel_format = DXGI_FORMAT_R8G8B8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
        }
        let texture_desc = D3D11_TEXTURE2D_DESC {
            Width: size.width.0 as u32,
            Height: size.height.0 as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: pixel_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind_flag.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture: Option<ID3D11Texture2D> = None;
        unsafe {
            // This only returns None if the device is lost, which we will recreate later.
            // So it's ok to return None here.
            self.device
                .CreateTexture2D(&texture_desc, None, Some(&mut texture))
                .ok()?;
        }
        let texture = texture.unwrap();

        let texture_list = match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };
        let index = texture_list.free_list.pop();
        let view = unsafe {
            let mut view = None;
            self.device
                .CreateShaderResourceView(&texture, None, Some(&mut view))
                .ok()?;
            [view]
        };
        let atlas_texture = DirectXAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            bytes_per_pixel,
            allocator: etagere::BucketedAtlasAllocator::new(device_size_to_etagere(size)),
            texture,
            view,
            live_atlas_keys: 0,
            dedicated,
            leases: std::collections::HashMap::new(),
        };
        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list.textures.get_mut(ix).unwrap().as_mut()
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list.textures.last_mut().unwrap().as_mut()
        }
    }

    fn texture(&self, id: AtlasTextureId) -> &DirectXAtlasTexture {
        match id.kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures[id.index as usize]
                .as_ref()
                .unwrap(),
            AtlasTextureKind::Polychrome => &self.polychrome_textures[id.index as usize]
                .as_ref()
                .unwrap(),
            AtlasTextureKind::Subpixel => {
                &self.subpixel_textures[id.index as usize].as_ref().unwrap()
            }
        }
    }
}

impl DirectXAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        // A picture's own texture holds the one picture.
        if self.dedicated && self.live_atlas_keys > 0 {
            return None;
        }
        // A tile of a shared texture has a ring of transparent pixels round it: a sprite sampled between pixels (the linear sampler) reads its own tile's
        // edge and the ring, never the tile next to it, which depends on the order the tiles were made in.
        let gutter = if self.dedicated { 0 } else { TILE_GUTTER };
        let allocation = self.allocator.allocate(device_size_to_etagere(size + size_all(2 * gutter)))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min) + point(DevicePixels(gutter), DevicePixels(gutter)),
                size,
            },
            padding: gutter as u32,
        };
        self.live_atlas_keys += 1;
        // The region the tile takes is the graphics memory recorded (a picture's own texture: the picture's bytes).
        let bytes = size.width.0.max(0) as usize * size.height.0.max(0) as usize * self.bytes_per_pixel as usize;
        self.leases.insert(tile.tile_id.0, gpui::gpu_memory::lease(gpui::gpu_memory::Kind::Atlas, bytes));
        Some(tile)
    }

    fn upload(
        &self,
        device_context: &ID3D11DeviceContext,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) {
        // `UpdateSubresource` reads `row_pitch * height` bytes from `bytes` based on the
        // `D3D11_BOX` below. If the caller hands us a slice shorter than that, the driver would
        // over-read past the end of the source buffer (potentially by multiple megabytes), so bail
        // out instead. This is a first-insert path rather than a per-frame one, so the check is
        // effectively free.
        let row_bytes = bounds.size.width.to_bytes(self.bytes_per_pixel as u8) as usize;
        let expected = row_bytes * bounds.size.height.0.max(0) as usize;
        if bytes.len() < expected {
            log::error!(
                "DirectXAtlasTexture::upload: source slice is {} bytes but the {}x{} region \
                 requires {} bytes; skipping upload to avoid a driver over-read",
                bytes.len(),
                bounds.size.width.0,
                bounds.size.height.0,
                expected,
            );
            return;
        }
        unsafe {
            device_context.UpdateSubresource(
                &self.texture,
                0,
                Some(&D3D11_BOX {
                    left: bounds.left().0 as u32,
                    top: bounds.top().0 as u32,
                    front: 0,
                    right: bounds.right().0 as u32,
                    bottom: bounds.bottom().0 as u32,
                    back: 1,
                }),
                bytes.as_ptr() as _,
                bounds.size.width.to_bytes(self.bytes_per_pixel as u8),
                0,
            );
        }
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&mut self) -> bool {
        self.live_atlas_keys == 0
    }
}

/// The transparent pixels round each tile of a shared texture (modified by ibis inc., ibisOffice #372: a glyph drawn between pixels took in an edge of the glyph
/// next to it in the texture, so the same file exported twice differed in a few pixels when the glyphs had been made in another order).
const TILE_GUTTER: i32 = 1;

fn size_all(n: i32) -> Size<DevicePixels> {
    Size { width: DevicePixels(n), height: DevicePixels(n) }
}

/// The tile's region with its gutter, and its bytes with zeros round them.
fn with_gutter(bounds: Bounds<DevicePixels>, bytes: &[u8], bytes_per_pixel: usize) -> (Bounds<DevicePixels>, Vec<u8>) {
    let g = TILE_GUTTER;
    let (w, h) = (bounds.size.width.0.max(0) as usize, bounds.size.height.0.max(0) as usize);
    let (pw, ph) = (w + 2 * g as usize, h + 2 * g as usize);
    let mut out = vec![0u8; pw * ph * bytes_per_pixel];
    for row in 0..h {
        let from = row * w * bytes_per_pixel;
        if from + w * bytes_per_pixel > bytes.len() {
            break;
        }
        let to = ((row + g as usize) * pw + g as usize) * bytes_per_pixel;
        out[to..to + w * bytes_per_pixel].copy_from_slice(&bytes[from..from + w * bytes_per_pixel]);
    }
    let padded = Bounds { origin: bounds.origin - point(DevicePixels(g), DevicePixels(g)), size: size(DevicePixels(pw as i32), DevicePixels(ph as i32)) };
    (padded, out)
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    etagere::Size::new(size.width.into(), size.height.into())
}

fn etagere_point_to_device(value: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels::from(value.x),
        y: DevicePixels::from(value.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{ImageId, RenderImageParams};
    use std::borrow::Cow;
    use windows::Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_WARP,
            Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice},
        },
    };

    fn create_atlas() -> Option<DirectXAtlas> {
        let mut device: Option<ID3D11Device> = None;
        let mut device_context: Option<ID3D11DeviceContext> = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut device_context),
            )
        }
        .ok()?;
        Some(DirectXAtlas::new(&device?, &device_context?))
    }

    fn make_image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
        })
    }

    fn insert_tile(atlas: &DirectXAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    /// K0414 (modified by ibis inc.): the texture of a picture taken out of the atlas is not found, and noted: the renderer leaves its sprites out.
    #[test]
    fn test_a_texture_that_is_not_there_is_not_found() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let size = Size { width: DevicePixels(300), height: DevicePixels(200) };
        let tile = insert_tile(&atlas, make_image_key(1), size);
        assert!(atlas.get_texture_view(tile.texture_id).is_some());
        let before = gpui::gpu_memory::missing_textures();
        atlas.remove(&make_image_key(1));
        assert!(atlas.get_texture_view(tile.texture_id).is_none());
        assert!(atlas.get_texture_view(AtlasTextureId { index: 999, kind: AtlasTextureKind::Polychrome }).is_none());
        assert_eq!(gpui::gpu_memory::missing_textures() - before, 2);
    }

    #[test]
    fn test_remove_deallocates_tile_space_for_reuse() {
        // Its tiles are counted in the process's graphics memory record too (modified by ibis inc.: it ran beside the tests that read the record and
        // made them fail now and then).
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        // (Not more than 128 px: a bigger picture has its own texture, K0120.)
        let big = Size {
            width: DevicePixels(100),
            height: DevicePixels(100),
        };

        let keeper_key = make_image_key(1);
        let big_key_a = make_image_key(2);
        let big_key_b = make_image_key(3);

        let keeper_tile = insert_tile(&atlas, keeper_key, small);
        let tile_a = insert_tile(&atlas, big_key_a.clone(), big);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);

        atlas.remove(&big_key_a);

        let tile_b = insert_tile(&atlas, big_key_b, big);
        assert_eq!(tile_b.texture_id, keeper_tile.texture_id);
    }

    /// The graphics memory record is shared by the whole process: the tests that read it run one at a time.
    static MEMORY_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn polychrome_textures(atlas: &DirectXAtlas) -> usize {
        atlas.0.lock().backend.polychrome_textures.textures.iter().filter(|t| t.is_some()).count()
    }

    /// K0120: a picture wider or taller than 128 px has a texture of its own, of its own size; 128 x 128 and smaller share the atlas.
    #[test]
    fn test_a_picture_over_128_px_has_a_texture_of_its_own() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let size = |w: i32, h: i32| Size { width: DevicePixels(w), height: DevicePixels(h) };
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        // 128 x 128 is small: the shared texture.
        let small = insert_tile(&atlas, make_image_key(1), size(128, 128));
        let shared = polychrome_textures(&atlas);
        assert_eq!(shared, 1);
        // Over 128 in either direction: a texture each, exactly the size of the picture (the bytes recorded are the picture's, 4 a pixel).
        let mut expected = 128 * 128 * 4;
        for (i, (w, h)) in [(129, 128), (128, 129), (129, 129), (1, 129), (129, 1), (300, 200), (1025, 1025)].into_iter().enumerate() {
            let tile = insert_tile(&atlas, make_image_key(10 + i), size(w, h));
            assert_ne!(tile.texture_id, small.texture_id, "{w} x {h} is not in the shared texture");
            assert_eq!(tile.bounds.origin, Point { x: DevicePixels(0), y: DevicePixels(0) });
            expected += (w * h * 4) as usize;
            assert_eq!(polychrome_textures(&atlas), shared + i + 1, "{w} x {h} has a texture of its own");
            assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, expected, "the graphics memory is the regions' bytes, nothing more");
        }
        // Dropping a picture frees its texture at once and gives its bytes back.
        let (w, h) = (1025, 1025);
        atlas.remove(&make_image_key(16));
        assert_eq!(polychrome_textures(&atlas), shared + 6);
        expected -= (w * h * 4) as usize;
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, expected);
        // And a small picture still goes to the shared texture.
        let again = insert_tile(&atlas, make_image_key(99), size(64, 64));
        assert_eq!(again.texture_id, small.texture_id);
    }

    /// K0120: small pictures are counted by the region they take.
    #[test]
    fn test_small_pictures_are_counted_by_their_regions() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        for i in 0..100 {
            insert_tile(&atlas, make_image_key(i), Size { width: DevicePixels(32), height: DevicePixels(32) });
        }
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, 100 * 32 * 32 * 4);
        for i in 0..100 {
            atlas.remove(&make_image_key(i));
        }
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas), before);
    }

    /// A picture of its own texture, counted by how many times the pixels are asked for (a picture is built once while it is in the atlas).
    fn insert_counting(atlas: &DirectXAtlas, key: AtlasKey, size: Size<DevicePixels>, builds: &std::cell::Cell<usize>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                builds.set(builds.get() + 1);
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    /// K0120 B02: the same pictures drawn frame after frame make no texture and free none (nothing is built again, the number of textures and the bytes stay).
    #[test]
    fn test_a_steady_state_makes_and_frees_no_texture() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let size = Size { width: DevicePixels(300), height: DevicePixels(200) };
        let builds = std::cell::Cell::new(0);
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        let tiles: Vec<AtlasTile> = (0..20).map(|i| insert_counting(&atlas, make_image_key(i), size, &builds)).collect();
        assert_eq!(builds.get(), 20);
        let (textures, bytes) = (polychrome_textures(&atlas), gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas));
        assert_eq!(textures, 20);
        assert_eq!(bytes - before, 20 * 300 * 200 * 4);
        for _frame in 0..120 {
            for (i, tile) in tiles.iter().enumerate() {
                let again = insert_counting(&atlas, make_image_key(i), size, &builds);
                assert_eq!(again.texture_id, tile.texture_id);
            }
        }
        assert_eq!(builds.get(), 20, "nothing is built again in 120 frames");
        assert_eq!(polychrome_textures(&atlas), textures, "no texture is made or freed");
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas), bytes);
    }

    /// K0120 B03 and B05: a picture that is dropped frees its texture at once (not at the next frame) and is made again, of the same size, when it is asked for.
    #[test]
    fn test_a_dropped_picture_frees_its_texture_at_once_and_is_made_again() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let size = Size { width: DevicePixels(1025), height: DevicePixels(513) };
        let builds = std::cell::Cell::new(0);
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        let first = insert_counting(&atlas, make_image_key(1), size, &builds);
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, 1025 * 513 * 4);
        atlas.remove(&make_image_key(1));
        // At once: no frame, no later call.
        assert_eq!(polychrome_textures(&atlas), 0);
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas), before);
        let second = insert_counting(&atlas, make_image_key(1), size, &builds);
        assert_eq!(builds.get(), 2, "it is read again when it is asked for");
        assert_eq!(second.bounds, first.bounds, "of the same size, at the texture's corner");
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, 1025 * 513 * 4);
    }

    /// K0120 B04: five pictures drawn in turn with room for three (the oldest taken out as the cache does): at no moment more than three textures, and no more
    /// pictures are made in a frame than are drawn in it.
    #[test]
    fn test_a_cache_too_small_for_its_pictures_makes_a_bounded_number_of_textures() {
        let _one_at_a_time = MEMORY_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(atlas) = create_atlas() else {
            return;
        };
        let size = Size { width: DevicePixels(256), height: DevicePixels(256) };
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        let mut live: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        for frame in 0..50 {
            let builds = std::cell::Cell::new(0);
            for picture in 0..5 {
                let key = make_image_key(picture);
                if !live.contains(&picture) {
                    if live.len() == 3 {
                        let oldest = live.pop_front().unwrap();
                        atlas.remove(&make_image_key(oldest));
                    }
                    live.push_back(picture);
                }
                insert_counting(&atlas, key, size, &builds);
                assert!(polychrome_textures(&atlas) <= 3, "frame {frame}: at most three textures");
                assert!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before <= 3 * 256 * 256 * 4);
            }
            assert!(builds.get() <= 5, "frame {frame}: no more pictures made than drawn ({})", builds.get());
        }
    }
}
