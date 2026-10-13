import { useLayoutEffect } from "react";
import api from "./axios";
import useAuth from "./useAuth";

export default function useAxios() {
  const { accessToken, setAccessToken } = useAuth();
  //
  useLayoutEffect(() => {
    const reqInterceptor = api.interceptors.request.use((config) => {
      if (accessToken && !config.headers.Authorization) {
        config.headers.Authorization = `Bearer ${accessToken}`;
      }
      return config;
    });

    const resInterceptor = api.interceptors.response.use(
      (response) => response,
      async (error) => {
        const prevRequest = error.config;
        if (!prevRequest) return Promise.reject(error);

        // More precise path checking
        const url = prevRequest.url || "";
        const isAuthPath =
          url.endsWith("auth/login") ||
          url.endsWith("auth/register") ||
          url.endsWith("refresh");

        if (
          (error?.response?.status === 401 ||
            error?.response?.status === 403) &&
          !prevRequest._retry &&
          !isAuthPath
        ) {
          prevRequest._retry = true;

          try {
            const res = await api.get("refresh");
            const { accessToken: newToken } = res.data;
            setAccessToken(newToken);

            prevRequest.headers.Authorization = `Bearer ${newToken}`;
            // console.log("Access token : ",newToken )
            return api(prevRequest);
          } catch (err) {
            console.error("Refresh failed, logging out...");
            setAccessToken(null);
            window.location.href = "/";
            return Promise.reject(err);
          }
        }

        return Promise.reject(error);
      },
    );

    return () => {
      api.interceptors.request.eject(reqInterceptor);
      api.interceptors.response.eject(resInterceptor);
    };
  }, [accessToken, setAccessToken]);

  return api;
}
