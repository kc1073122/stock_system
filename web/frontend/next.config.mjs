/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  async rewrites() {
    const internalApi = (
      process.env.INTERNAL_API_URL || "http://127.0.0.1:8080"
    ).replace(/\/+$/, "");
    return [
      {
        source: "/api/:path*",
        destination: `${internalApi}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
