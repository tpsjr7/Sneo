#include "encoder.hpp"
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

namespace muse::vision {
using Microsoft::WRL::ComPtr;

bool decode_image(const uint8_t* data, size_t bytes, Rgb& out, std::string& err) {
    if (!data || !bytes || bytes > (32u << 20)) {
        err = "Empty image or image larger than 32 MiB";
        return false;
    }
    struct Apartment {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Apartment() { if (SUCCEEDED(hr)) CoUninitialize(); }
    } com;
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    GUID format{};
    UINT w = 0, h = 0;
    if ((FAILED(com.hr) && com.hr != RPC_E_CHANGED_MODE) ||
        FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateStream(&stream)) ||
        FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(bytes))) ||
        FAILED(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetContainerFormat(&format)) ||
        (format != GUID_ContainerFormatPng && format != GUID_ContainerFormatJpeg) ||
        FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&w, &h)) ||
        !w || !h || uint64_t(w)*h > 40000000 || w > 65535 || h > 65535) {
        err = "Expected a PNG or JPEG within the 40 megapixel limit";
        return false;
    }
    const UINT n = w*h;
    std::vector<uint8_t> rgba(4*n);
    if (FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA,
               WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)) ||
        FAILED(converter->CopyPixels(nullptr, 4*w, 4*n, rgba.data()))) {
        err = "Failed to decode image pixels";
        return false;
    }
    out.w = w;
    out.h = h;
    out.px.resize(3*n);
    std::vector<uint8_t> alpha(n);
    for (UINT i = 0; i < n; ++i) {
        std::copy_n(&rgba[4*i], 3, &out.px[3*i]);
        alpha[i] = rgba[4*i+3];
    }
    composite_white(out, alpha);
    return true;
}
}
